"""Causal technical factor calculations over strictly backward-looking windows [t-W, t]."""

from __future__ import annotations

import numpy as np
import pandas as pd

from poc.data.schema import validate_market_panel


def _log_return_over_window(
    prices: pd.Series,
    lookback_days: int,
    skip_days: int = 0,
) -> pd.Series:
    if lookback_days <= skip_days:
        raise ValueError("lookback_days must be greater than skip_days.")
    grouped = prices.groupby(level="ticker", group_keys=False)
    end_price = grouped.shift(skip_days) if skip_days > 0 else prices
    start_price = grouped.shift(lookback_days)
    return np.log(end_price / start_price)


def compute_technical_factors(
    panel: pd.DataFrame,
    price_field: str = "adj_close",
    momentum_12_1_lookback: int = 252,
    momentum_12_1_skip: int = 21,
    momentum_3m_lookback: int = 63,
    vol_window: int = 21,
    vol_annualization: int = 252,
    reversal_lookback: int = 5,
) -> pd.DataFrame:
    """Compute causal momentum, realized volatility, and short-term reversal factors.

    Returns a DataFrame indexed by `["date", "ticker"]` with columns:
    `["momentum_12_1", "momentum_3m", "realized_vol_21", "reversal_5"]`.
    """
    validate_market_panel(panel, required_columns=(price_field,))
    prices = panel[price_field]

    daily_log_ret = np.log(prices / prices.groupby(level="ticker", group_keys=False).shift(1))
    realized_vol = daily_log_ret.groupby(level="ticker", group_keys=False).transform(
        lambda s: s.rolling(window=vol_window, min_periods=vol_window).std(ddof=1)
    ) * np.sqrt(vol_annualization)

    return pd.DataFrame(
        {
            "momentum_12_1": _log_return_over_window(
                prices, lookback_days=momentum_12_1_lookback, skip_days=momentum_12_1_skip
            ),
            "momentum_3m": _log_return_over_window(prices, lookback_days=momentum_3m_lookback),
            "realized_vol_21": realized_vol,
            "reversal_5": -_log_return_over_window(prices, lookback_days=reversal_lookback),
        },
        index=panel.index,
    )


def compute_extended_momentum_factors(
    panel: pd.DataFrame,
    price_field: str = "adj_close",
    momentum_1m_lookback: int = 21,
    dist_high_window: int = 252,
    ma_window: int = 21,
) -> pd.DataFrame:
    """Compute causal 1-month momentum, 52-week high distance, and MA ratio.

    References:
    - Gu, Kelly & Xiu (2020) for short/medium-term momentum.
    - George & Hwang (2004) & Qlib Alpha158 for distance-to-high and MA ratios.
    """
    validate_market_panel(panel, required_columns=(price_field, "high"))
    prices = panel[price_field]
    highs = panel["high"]

    rolling_high = highs.groupby(level="ticker", group_keys=False).transform(
        lambda s: s.rolling(window=dist_high_window, min_periods=dist_high_window).max()
    )
    rolling_ma = prices.groupby(level="ticker", group_keys=False).transform(
        lambda s: s.rolling(window=ma_window, min_periods=ma_window).mean()
    )

    return pd.DataFrame(
        {
            "momentum_1m": _log_return_over_window(prices, lookback_days=momentum_1m_lookback),
            "dist_high_252": prices / rolling_high.replace(0.0, np.nan) - 1.0,
            "ma_ratio_21": prices / rolling_ma.replace(0.0, np.nan) - 1.0,
        },
        index=panel.index,
    )


def compute_candlestick_factors(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute same-day OHLC candlestick microstructure descriptors (strictly causal at t).

    Returns columns `["intraday_ret", "klen", "close_pos"]`:
    - `intraday_ret`: (close - open) / open (Qlib Alpha158 KMID).
    - `klen`: (high - low) / open (Qlib Alpha158 KLEN).
    - `close_pos`: (close - low) / (high - low) (Kakushadze 2016 Alpha #101 family).
    """
    validate_market_panel(panel, required_columns=("open", "high", "low", "close"))
    safe_open = panel["open"].replace(0.0, np.nan)
    hl_diff = panel["high"] - panel["low"]
    hl_range = hl_diff.replace(0.0, np.nan)
    raw_close_pos = (panel["close"] - panel["low"]) / hl_range
    # Flat bars (high == low) map to neutral midpoint 0.5 when OHLC values are finite.
    finite_hlc = panel["high"].notna() & panel["low"].notna() & panel["close"].notna()
    close_pos = raw_close_pos.where(~(finite_hlc & (hl_diff <= 0.0)), 0.5)

    return pd.DataFrame(
        {
            "intraday_ret": (panel["close"] - panel["open"]) / safe_open,
            "klen": hl_diff / safe_open,
            "close_pos": close_pos,
        },
        index=panel.index,
    )
