"""Unit tests and lookahead leakage checks for causal volatility and tail-risk factors."""

import numpy as np
import pandas as pd
import pytest

from poc.factors.volatility import compute_volatility_factors


def _make_ohlc_panel(n_days: int = 120) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rng = np.random.default_rng(123)
    rows = []
    for ticker, drift in [("SPY", 0.0003), ("QQQ", 0.0005)]:
        rets = drift + 0.012 * rng.standard_normal(n_days)
        closes = 100.0 * np.exp(np.cumsum(rets))
        opens = closes * np.exp(0.002 * rng.standard_normal(n_days))
        highs = np.maximum(opens, closes) * (1.0 + np.abs(0.004 * rng.standard_normal(n_days)))
        lows = np.minimum(opens, closes) * (1.0 - np.abs(0.004 * rng.standard_normal(n_days)))
        for dt, o, h, l_px, c in zip(dates, opens, highs, lows, closes, strict=True):
            rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "open": o,
                    "high": h,
                    "low": l_px,
                    "close": c,
                    "adj_close": c,
                    "volume": 1_000_000.0,
                }
            )
    return pd.DataFrame(rows).set_index(["date", "ticker"]).sort_index()


@pytest.mark.quick
def test_volatility_factors_columns_and_bounds():
    panel = _make_ohlc_panel(n_days=100)
    vol = compute_volatility_factors(panel)

    assert list(vol.columns) == [
        "garman_klass_vol_21",
        "downside_vol_21",
        "skew_21",
        "max_drawdown_63",
    ]
    assert (vol["garman_klass_vol_21"].dropna() >= 0.0).all()
    assert (vol["downside_vol_21"].dropna() >= 0.0).all()
    assert (vol["max_drawdown_63"].dropna() <= 0.0).all()


@pytest.mark.quick
def test_volatility_factors_are_strictly_causal():
    panel = _make_ohlc_panel(n_days=100)
    baseline = compute_volatility_factors(panel)

    cutoff = pd.Timestamp("2023-03-31")
    perturbed = panel.copy()
    future_mask = perturbed.index.get_level_values("date") > cutoff
    for col in ("open", "high", "low", "close", "adj_close"):
        perturbed.loc[future_mask, col] *= 2.5

    recomputed = compute_volatility_factors(perturbed)
    past_mask = baseline.index.get_level_values("date") <= cutoff
    pd.testing.assert_frame_equal(baseline.loc[past_mask], recomputed.loc[past_mask])
