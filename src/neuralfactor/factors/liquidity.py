"""Causal liquidity factor calculations (Amihud illiquidity and turnover ratio)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuralfactor.data.schema import validate_market_panel


def compute_liquidity_factors(
    panel: pd.DataFrame,
    price_field: str = "adj_close",
    amihud_window: int = 21,
    turnover_window: int = 21,
) -> pd.DataFrame:
    """Compute causal Amihud illiquidity and relative turnover ratio over [t-W, t].

    Returns a DataFrame indexed by `["date", "ticker"]` with columns:
    `["amihud_21", "turnover_21"]`.
    """
    validate_market_panel(panel, required_columns=(price_field, "close", "volume"))
    prices = panel[price_field]
    prev_prices = prices.groupby(level="ticker", group_keys=False).shift(1)
    abs_ret = (prices / prev_prices - 1.0).abs()

    dollar_volume = (panel["close"] * panel["volume"]).replace(0.0, np.nan)
    daily_amihud = (abs_ret / dollar_volume) * 1e6

    amihud_21 = daily_amihud.groupby(level="ticker", group_keys=False).transform(
        lambda s: s.rolling(window=amihud_window, min_periods=amihud_window).mean()
    )

    rolling_vol = (
        panel["volume"]
        .groupby(level="ticker", group_keys=False)
        .transform(lambda s: s.rolling(window=turnover_window, min_periods=turnover_window).mean())
    )
    turnover_21 = panel["volume"] / rolling_vol.replace(0.0, np.nan)

    return pd.DataFrame(
        {
            "amihud_21": amihud_21,
            "turnover_21": turnover_21,
        },
        index=panel.index,
    )
