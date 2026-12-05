"""Unit tests and lookahead leakage checks for causal technical factors."""

import numpy as np
import pandas as pd
import pytest

from neuralfactor.factors.technical import compute_technical_factors


def _make_price_panel(n_days: int = 300) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rng = np.random.default_rng(42)
    rows = []
    for ticker, drift in [("SPY", 0.0004), ("QQQ", 0.0006)]:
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
def test_technical_factors_columns_and_warmup():
    panel = _make_price_panel(n_days=280)
    factors = compute_technical_factors(panel)

    assert list(factors.columns) == [
        "momentum_12_1",
        "momentum_3m",
        "realized_vol_21",
        "reversal_5",
    ]
    spy = factors.xs("SPY", level="ticker")
    assert spy["momentum_12_1"].iloc[:252].isna().all()
    assert spy["momentum_12_1"].iloc[252:].notna().all()
    assert (spy["realized_vol_21"].dropna() >= 0.0).all()


@pytest.mark.quick
def test_technical_factors_are_strictly_causal():
    panel = _make_price_panel(n_days=280)
    baseline = compute_technical_factors(panel)

    cutoff = pd.Timestamp("2024-01-15")
    perturbed = panel.copy()
    future_mask = perturbed.index.get_level_values("date") > cutoff
    perturbed.loc[future_mask, "adj_close"] *= 3.5

    recomputed = compute_technical_factors(perturbed)
    past_mask = baseline.index.get_level_values("date") <= cutoff
    pd.testing.assert_frame_equal(baseline.loc[past_mask], recomputed.loc[past_mask])
