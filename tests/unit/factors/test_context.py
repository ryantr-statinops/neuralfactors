"""Unit tests and causality checks for macro context features Z_t."""

import numpy as np
import pandas as pd
import pytest

from neuralfactor.factors.context import compute_context_features


def _make_panel(n_days: int = 120) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    rng = np.random.default_rng(11)
    rows = []
    for ticker in ["SPY", "QQQ", "IWM"]:
        px = 100.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(n_days)))
        vol = 2_000_000.0 * (1.0 + 0.1 * rng.random(n_days))
        for dt, p, v in zip(dates, px, vol, strict=True):
            rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "open": p,
                    "high": p,
                    "low": p,
                    "close": p,
                    "adj_close": p,
                    "volume": v,
                }
            )
    return pd.DataFrame(rows).set_index(["date", "ticker"]).sort_index()


@pytest.mark.quick
def test_context_features_columns_and_causality():
    panel = _make_panel(n_days=120)
    dates = pd.DatetimeIndex(panel.index.get_level_values("date").unique()).sort_values()
    spread = pd.Series(np.linspace(0.5, 1.5, len(dates)), index=dates)

    baseline = compute_context_features(panel, vol_window=10, zscore_window=20, yield_spread=spread)
    assert list(baseline.columns) == [
        "realized_vol_regime",
        "yield_curve_slope",
        "liquidity_stress",
    ]
    assert baseline.iloc[35:].notna().all().all()

    cutoff = dates[70]
    perturbed_panel = panel.copy()
    perturbed_panel.loc[perturbed_panel.index.get_level_values("date") > cutoff, "adj_close"] *= 4.0
    perturbed_spread = spread.copy()
    perturbed_spread.loc[perturbed_spread.index > cutoff] += 10.0

    recomputed = compute_context_features(
        perturbed_panel, vol_window=10, zscore_window=20, yield_spread=perturbed_spread
    )
    pd.testing.assert_frame_equal(
        baseline.loc[baseline.index <= cutoff],
        recomputed.loc[recomputed.index <= cutoff],
    )
