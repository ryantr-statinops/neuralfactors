"""Unit tests and lookahead leakage checks for cross-asset risk factors."""

import numpy as np
import pandas as pd
import pytest

from poc.factors.cross_asset import compute_cross_asset_factors


def _make_cross_asset_panel(n_days: int = 100) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rng = np.random.default_rng(77)
    rows = []
    for ticker, drift in [("SPY", 0.0004), ("QQQ", 0.0006), ("TLT", 0.0001)]:
        rets = drift + 0.01 * rng.standard_normal(n_days)
        prices = 100.0 * np.exp(np.cumsum(rets))
        for dt, px in zip(dates, prices, strict=True):
            rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "adj_close": px,
                    "volume": 1_000_000.0,
                }
            )
    return pd.DataFrame(rows).set_index(["date", "ticker"]).sort_index()


@pytest.mark.quick
def test_cross_asset_factors_properties():
    panel = _make_cross_asset_panel(n_days=100)
    ca = compute_cross_asset_factors(panel)

    assert list(ca.columns) == ["beta_spy_63", "idio_vol_63", "corr_tlt_63"]
    spy = ca.xs("SPY", level="ticker").dropna()
    assert np.allclose(spy["beta_spy_63"].to_numpy(), 1.0, atol=1e-6)
    assert np.allclose(spy["idio_vol_63"].to_numpy(), 0.0, atol=1e-6)

    valid_corr = ca["corr_tlt_63"].dropna()
    assert ((valid_corr >= -1.000001) & (valid_corr <= 1.000001)).all()


@pytest.mark.quick
def test_cross_asset_factors_are_strictly_causal():
    panel = _make_cross_asset_panel(n_days=100)
    baseline = compute_cross_asset_factors(panel)

    cutoff = pd.Timestamp("2023-04-14")
    perturbed = panel.copy()
    future_mask = perturbed.index.get_level_values("date") > cutoff
    perturbed.loc[future_mask, "adj_close"] *= 4.0

    recomputed = compute_cross_asset_factors(perturbed)
    past_mask = baseline.index.get_level_values("date") <= cutoff
    pd.testing.assert_frame_equal(baseline.loc[past_mask], recomputed.loc[past_mask])
