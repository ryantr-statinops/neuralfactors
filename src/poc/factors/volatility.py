"""Causal volatility and tail-risk factor calculations over [t-W, t]."""

from __future__ import annotations

import numpy as np
import pandas as pd

from poc.data.schema import validate_market_panel


def compute_volatility_factors(
    panel: pd.DataFrame,
    price_field: str = "adj_close",
    gk_window: int = 21,
    downside_window: int = 21,
    skew_window: int = 21,
    drawdown_window: int = 63,
    annualization: int = 252,
) -> pd.DataFrame:
    """Compute causal OHLC range-based volatility and tail-risk descriptors.

    Returns a DataFrame indexed by `["date", "ticker"]` with columns:
    `["garman_klass_vol_21", "downside_vol_21", "skew_21", "max_drawdown_63"]`.

    References:
    - Garman & Klass (1980) for range-based OHLC volatility.
    - Sortino & van der Meer (1991) for downside semi-volatility.
    - Amaya et al. (2015) for realized return skewness.
    """
    validate_market_panel(panel, required_columns=(price_field, "open", "high", "low", "close"))
    prices = panel[price_field]
    grouped_prices = prices.groupby(level="ticker", group_keys=False)
    daily_log_ret = np.log(prices / grouped_prices.shift(1))

    # Garman-Klass daily variance using OHLC bars
    log_hl = np.log(panel["high"] / panel["low"].replace(0.0, np.nan))
    log_co = np.log(panel["close"] / panel["open"].replace(0.0, np.nan))
    gk_var_daily = 0.5 * (log_hl**2) - (2.0 * np.log(2.0) - 1.0) * (log_co**2)
    gk_vol = (
        gk_var_daily.groupby(level="ticker", group_keys=False)
        .transform(lambda s: s.rolling(window=gk_window, min_periods=gk_window).mean())
        .clip(lower=0.0)
        .pow(0.5)
        * np.sqrt(annualization)
    )

    downside_sq = daily_log_ret.clip(upper=0.0) ** 2
    downside_vol = (
        downside_sq.groupby(level="ticker", group_keys=False)
        .transform(lambda s: s.rolling(window=downside_window, min_periods=downside_window).mean())
        .pow(0.5)
        * np.sqrt(annualization)
    )

    skew_21 = daily_log_ret.groupby(level="ticker", group_keys=False).transform(
        lambda s: s.rolling(window=skew_window, min_periods=skew_window).skew()
    )

    rolling_peak = grouped_prices.transform(
        lambda s: s.rolling(window=drawdown_window, min_periods=1).max()
    )
    dd_series = prices / rolling_peak.replace(0.0, np.nan) - 1.0
    max_drawdown_63 = dd_series.groupby(level="ticker", group_keys=False).transform(
        lambda s: s.rolling(window=drawdown_window, min_periods=drawdown_window).min()
    )

    return pd.DataFrame(
        {
            "garman_klass_vol_21": gk_vol,
            "downside_vol_21": downside_vol,
            "skew_21": skew_21,
            "max_drawdown_63": max_drawdown_63,
        },
        index=panel.index,
    )
