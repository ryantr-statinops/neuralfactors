"""Unit tests and causal leakage checks for expanded factors and factor registry."""

import numpy as np
import pandas as pd
import pytest

from poc.factors.registry import (
    EXPANDED_ASSET_FACTORS,
    EXPANDED_CONTEXT_FACTORS,
    LEGACY_ASSET_FACTORS,
    compute_context_panel,
    compute_factor_panel,
)


def _make_full_ohlcv_panel(n_days: int = 300) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rng = np.random.default_rng(99)
    rows = []
    for ticker, drift in [("SPY", 0.0004), ("QQQ", 0.0006), ("TLT", 0.0001)]:
        rets = drift + 0.011 * rng.standard_normal(n_days)
        closes = 100.0 * np.exp(np.cumsum(rets))
        opens = closes * np.exp(0.002 * rng.standard_normal(n_days))
        highs = np.maximum(opens, closes) * (1.0 + np.abs(0.004 * rng.standard_normal(n_days)))
        lows = np.minimum(opens, closes) * (1.0 - np.abs(0.004 * rng.standard_normal(n_days)))
        vols = 1_000_000.0 * (1.0 + np.abs(0.25 * rng.standard_normal(n_days)))
        for dt, o, h, l_px, c, v in zip(dates, opens, highs, lows, closes, vols, strict=True):
            rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "open": o,
                    "high": h,
                    "low": l_px,
                    "close": c,
                    "adj_close": c,
                    "volume": v,
                }
            )
    return pd.DataFrame(rows).set_index(["date", "ticker"]).sort_index()


@pytest.mark.quick
def test_registry_legacy_and_expanded_columns():
    panel = _make_full_ohlcv_panel(n_days=280)

    legacy = compute_factor_panel(panel, factor_columns=LEGACY_ASSET_FACTORS)
    assert list(legacy.columns) == list(LEGACY_ASSET_FACTORS)

    expanded = compute_factor_panel(panel)
    assert list(expanded.columns) == list(EXPANDED_ASSET_FACTORS)
    assert len(expanded.columns) == 21
    assert expanded.xs("SPY", level="ticker").iloc[255:].notna().all().all()

    ctx = compute_context_panel(panel)
    assert list(ctx.columns) == list(EXPANDED_CONTEXT_FACTORS)
    assert len(ctx.columns) == 5

    with pytest.raises(ValueError, match="Unknown factor columns"):
        compute_factor_panel(panel, factor_columns=["nonexistent_factor"])


@pytest.mark.quick
def test_expanded_registry_and_context_are_strictly_causal():
    panel = _make_full_ohlcv_panel(n_days=280)
    base_factors = compute_factor_panel(panel)
    base_ctx = compute_context_panel(panel)

    cutoff = pd.Timestamp("2024-01-10")
    perturbed = panel.copy()
    future_mask = perturbed.index.get_level_values("date") > cutoff
    for col in ("open", "high", "low", "close", "adj_close", "volume"):
        perturbed.loc[future_mask, col] *= 2.0

    re_factors = compute_factor_panel(perturbed)
    re_ctx = compute_context_panel(perturbed)

    past_f_mask = base_factors.index.get_level_values("date") <= cutoff
    past_c_mask = base_ctx.index <= cutoff
    pd.testing.assert_frame_equal(base_factors.loc[past_f_mask], re_factors.loc[past_f_mask])
    pd.testing.assert_frame_equal(base_ctx.loc[past_c_mask], re_ctx.loc[past_c_mask])
