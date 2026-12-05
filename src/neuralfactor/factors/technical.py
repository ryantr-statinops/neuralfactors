"""Causal technical factor calculations over strictly backward-looking windows [t-W, t]."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuralfactor.data.schema import validate_market_panel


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
