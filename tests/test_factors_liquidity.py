"""Unit tests and causality checks for liquidity factors."""

import numpy as np
import pandas as pd
import pytest

from neuralfactor.factors.liquidity import compute_liquidity_factors


def _make_liquidity_panel(n_days: int = 40) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    rng = np.random.default_rng(7)
    rows = []
    for ticker, vol_scale in [("SPY", 5_000_000.0), ("IWM", 1_000_000.0)]:
        prices = 100.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(n_days)))
        vols = vol_scale * (1.0 + 0.2 * rng.random(n_days))
        for dt, px, vol in zip(dates, prices, vols, strict=True):
            rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "adj_close": px,
                    "volume": vol,
                }
            )
    return pd.DataFrame(rows).set_index(["date", "ticker"]).sort_index()


@pytest.mark.quick
def test_liquidity_factors_columns_and_causality():
    panel = _make_liquidity_panel(n_days=40)
    baseline = compute_liquidity_factors(panel)

    assert list(baseline.columns) == ["amihud_21", "turnover_21"]
    iwm = baseline.xs("IWM", level="ticker")
    assert iwm["amihud_21"].iloc[:21].isna().all()
    assert iwm["amihud_21"].iloc[21:].notna().all()
    assert (iwm["turnover_21"].dropna() > 0).all()

    cutoff = pd.Timestamp("2024-02-05")
    perturbed = panel.copy()
    future_mask = perturbed.index.get_level_values("date") > cutoff
    perturbed.loc[future_mask, "volume"] *= 10.0
    recomputed = compute_liquidity_factors(perturbed)

    past_mask = baseline.index.get_level_values("date") <= cutoff
    pd.testing.assert_frame_equal(baseline.loc[past_mask], recomputed.loc[past_mask])
