"""Unified factor registry for computing legacy or expanded OHLCV factor panels."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from poc.factors.context import compute_context_features
from poc.factors.cross_asset import compute_cross_asset_factors
from poc.factors.liquidity import (
    compute_extended_liquidity_factors,
    compute_liquidity_factors,
)
from poc.factors.technical import (
    compute_candlestick_factors,
    compute_extended_momentum_factors,
    compute_technical_factors,
)
from poc.factors.volatility import compute_volatility_factors

LEGACY_ASSET_FACTORS: tuple[str, ...] = (
    "momentum_12_1",
    "momentum_3m",
    "realized_vol_21",
    "reversal_5",
    "amihud_21",
    "turnover_21",
)

EXPANDED_ASSET_FACTORS: tuple[str, ...] = (
    "momentum_12_1",
    "momentum_3m",
    "momentum_1m",
    "realized_vol_21",
    "reversal_5",
    "dist_high_252",
    "ma_ratio_21",
    "intraday_ret",
    "klen",
    "close_pos",
    "garman_klass_vol_21",
    "downside_vol_21",
    "skew_21",
    "max_drawdown_63",
    "amihud_21",
    "turnover_21",
    "pv_corr_21",
    "volume_vol_21",
    "beta_spy_63",
    "idio_vol_63",
    "corr_tlt_63",
)

LEGACY_CONTEXT_FACTORS: tuple[str, ...] = (
    "realized_vol_regime",
    "yield_curve_slope",
    "liquidity_stress",
)

EXPANDED_CONTEXT_FACTORS: tuple[str, ...] = (
    "realized_vol_regime",
    "yield_curve_slope",
    "liquidity_stress",
    "cross_sectional_dispersion",
    "equity_bond_corr",
)

_CORE_TECH = {"momentum_12_1", "momentum_3m", "realized_vol_21", "reversal_5"}
_EXT_MOM = {"momentum_1m", "dist_high_252", "ma_ratio_21"}
_CANDLE = {"intraday_ret", "klen", "close_pos"}
_VOL = {"garman_klass_vol_21", "downside_vol_21", "skew_21", "max_drawdown_63"}
_CORE_LIQ = {"amihud_21", "turnover_21"}
_EXT_LIQ = {"pv_corr_21", "volume_vol_21"}
_CROSS = {"beta_spy_63", "idio_vol_63", "corr_tlt_63"}


def compute_factor_panel(
    panel: pd.DataFrame,
    factor_columns: Sequence[str] | None = None,
    price_field: str = "adj_close",
    market_ticker: str = "SPY",
    bond_ticker: str = "TLT",
) -> pd.DataFrame:
    """Compute requested causal asset factors in the exact column order specified."""
    target_cols = (
        list(factor_columns) if factor_columns is not None else list(EXPANDED_ASSET_FACTORS)
    )
    requested = set(target_cols)
    known = set(EXPANDED_ASSET_FACTORS)
    unknown = requested - known
    if unknown:
        raise ValueError(f"Unknown factor columns requested: {sorted(unknown)}")

    frames: list[pd.DataFrame] = []
    if requested & _CORE_TECH:
        frames.append(compute_technical_factors(panel, price_field=price_field))
    if requested & _EXT_MOM:
        frames.append(compute_extended_momentum_factors(panel, price_field=price_field))
    if requested & _CANDLE:
        frames.append(compute_candlestick_factors(panel))
    if requested & _VOL:
        frames.append(compute_volatility_factors(panel, price_field=price_field))
    if requested & _CORE_LIQ:
        frames.append(compute_liquidity_factors(panel, price_field=price_field))
    if requested & _EXT_LIQ:
        frames.append(compute_extended_liquidity_factors(panel, price_field=price_field))
    if requested & _CROSS:
        frames.append(
            compute_cross_asset_factors(
                panel,
                price_field=price_field,
                market_ticker=market_ticker,
                bond_ticker=bond_ticker,
            )
        )

    combined = pd.concat(frames, axis=1)
    return combined[target_cols]


def compute_context_panel(
    panel: pd.DataFrame,
    context_columns: Sequence[str] | None = None,
    price_field: str = "adj_close",
    yield_spread: pd.Series | None = None,
    market_ticker: str = "SPY",
    bond_ticker: str = "TLT",
) -> pd.DataFrame:
    """Compute requested causal macro/regime context columns in exact order."""
    target_cols = (
        list(context_columns) if context_columns is not None else list(EXPANDED_CONTEXT_FACTORS)
    )
    requested = set(target_cols)
    known = set(EXPANDED_CONTEXT_FACTORS)
    unknown = requested - known
    if unknown:
        raise ValueError(f"Unknown context columns requested: {sorted(unknown)}")

    include_extended = bool(requested & {"cross_sectional_dispersion", "equity_bond_corr"})
    ctx = compute_context_features(
        panel,
        price_field=price_field,
        yield_spread=yield_spread,
        include_extended=include_extended,
        market_ticker=market_ticker,
        bond_ticker=bond_ticker,
    )
    return ctx[target_cols]
