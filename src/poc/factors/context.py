"""Causal macro and market regime context features Z_t over [t-W, t]."""

from __future__ import annotations

import numpy as np
import pandas as pd

from poc.data.schema import (
    CONTEXT_INDEX_NAME,
    validate_context_frame,
    validate_market_panel,
)
from poc.factors.liquidity import compute_liquidity_factors


def _causal_rolling_zscore(series: pd.Series, window: int, eps: float = 1e-8) -> pd.Series:
    """Standardize a 1D time series using strictly backward-looking [t-W, t] statistics."""
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std(ddof=1)
    safe_std = std.where(std > eps, np.nan)
    z = (series - mean) / safe_std
    return z.where(~(series.notna() & safe_std.isna()), 0.0)


def compute_context_features(
    panel: pd.DataFrame,
    price_field: str = "adj_close",
    vol_window: int = 21,
    zscore_window: int = 252,
    yield_spread: pd.Series | None = None,
    amihud_series: pd.Series | None = None,
    include_extended: bool = False,
    corr_window: int = 63,
    market_ticker: str = "SPY",
    bond_ticker: str = "TLT",
) -> pd.DataFrame:
    """Compute point-in-time causal macro context Z_t.

    Columns (default):
    - `realized_vol_regime`: causal rolling z-score of cross-sectional market volatility.
    - `yield_curve_slope`: causal rolling z-score of `yield_spread` (or 0.0 if omitted).
    - `liquidity_stress`: causal rolling z-score of cross-sectional mean Amihud illiquidity.

    Additional columns when `include_extended=True`:
    - `cross_sectional_dispersion`: causal z-score of daily cross-sectional return std (Stivers & Sun, 2010).
    - `equity_bond_corr`: causal z-score of rolling equity-bond correlation (Baele et al., 2010).
    """
    validate_market_panel(panel, required_columns=(price_field, "close", "volume"))
    prices = panel[price_field]
    daily_ret = np.log(prices / prices.groupby(level="ticker", group_keys=False).shift(1))

    # Equal-weighted market return series indexed by date
    mkt_ret = daily_ret.groupby(level="date").mean().sort_index()
    mkt_vol = mkt_ret.rolling(window=vol_window, min_periods=vol_window).std(ddof=1) * np.sqrt(252)
    realized_vol_regime = _causal_rolling_zscore(mkt_vol, window=zscore_window)

    if amihud_series is None:
        liq = compute_liquidity_factors(panel, price_field=price_field, amihud_window=vol_window)
        amihud_series = liq["amihud_21"]
    mean_amihud = amihud_series.groupby(level="date").mean().reindex(mkt_ret.index)
    liquidity_stress = _causal_rolling_zscore(mean_amihud, window=zscore_window)

    if yield_spread is not None:
        ys = yield_spread.copy()
        ys.index = pd.to_datetime(ys.index).tz_localize(None)
        # Forward-fill only (past -> present), never backfill future macro prints
        aligned_ys = ys.sort_index().reindex(mkt_ret.index, method="ffill")
        yield_curve_slope = _causal_rolling_zscore(aligned_ys, window=zscore_window)
    else:
        yield_curve_slope = pd.Series(0.0, index=mkt_ret.index, dtype=float)

    data = {
        "realized_vol_regime": realized_vol_regime,
        "yield_curve_slope": yield_curve_slope,
        "liquidity_stress": liquidity_stress,
    }

    if include_extended:
        cs_disp = daily_ret.groupby(level="date").std(ddof=0).reindex(mkt_ret.index)
        data["cross_sectional_dispersion"] = _causal_rolling_zscore(cs_disp, window=zscore_window)

        ret_wide = daily_ret.unstack(level="ticker").sort_index().reindex(mkt_ret.index)
        if market_ticker in ret_wide.columns and bond_ticker in ret_wide.columns:
            eq_bond_raw = (
                ret_wide[market_ticker]
                .rolling(window=corr_window, min_periods=corr_window)
                .corr(ret_wide[bond_ticker])
            )
            data["equity_bond_corr"] = _causal_rolling_zscore(eq_bond_raw, window=zscore_window)
        else:
            data["equity_bond_corr"] = pd.Series(0.0, index=mkt_ret.index, dtype=float)

    ctx = pd.DataFrame(
        data,
        index=pd.DatetimeIndex(mkt_ret.index, name=CONTEXT_INDEX_NAME),
    )
    return validate_context_frame(ctx, context_columns=list(ctx.columns))
