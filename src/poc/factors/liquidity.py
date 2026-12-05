"""Causal liquidity factor calculations (Amihud illiquidity and turnover ratio)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from poc.data.schema import validate_market_panel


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


def compute_extended_liquidity_factors(
    panel: pd.DataFrame,
    price_field: str = "adj_close",
    pv_corr_window: int = 21,
    volume_vol_window: int = 21,
) -> pd.DataFrame:
    """Compute causal price-volume correlation and volume coefficient of variation.

    Returns columns `["pv_corr_21", "volume_vol_21"]`:
    - `pv_corr_21`: rolling correlation between daily log returns and log(1 + volume) (Qlib Alpha158 / WorldQuant 101).
    - `volume_vol_21`: rolling std(volume) / mean(volume) (Chordia et al., 2001).
    """
    validate_market_panel(panel, required_columns=(price_field, "volume"))
    prices = panel[price_field]
    daily_log_ret = np.log(prices / prices.groupby(level="ticker", group_keys=False).shift(1))
    log_vol = np.log1p(panel["volume"].clip(lower=0.0))

    # Compute per-ticker rolling correlation safely; constant volume maps to 0.0 after warmup
    pv_corr = pd.Series(np.nan, index=panel.index, dtype=float)
    for ticker, idx in panel.groupby(level="ticker").groups.items():
        _ = ticker
        r_s = daily_log_ret.loc[idx]
        v_s = log_vol.loc[idx]
        corr_s = r_s.rolling(window=pv_corr_window, min_periods=pv_corr_window).corr(v_s)
        valid_pairs = (r_s.notna() & v_s.notna()).rolling(
            window=pv_corr_window, min_periods=pv_corr_window
        ).sum() >= pv_corr_window
        pv_corr.loc[idx] = corr_s.where(~(valid_pairs & corr_s.isna()), 0.0)

    vol_grouped = panel["volume"].groupby(level="ticker", group_keys=False)
    vol_mean = vol_grouped.transform(
        lambda s: s.rolling(window=volume_vol_window, min_periods=volume_vol_window).mean()
    )
    vol_std = vol_grouped.transform(
        lambda s: s.rolling(window=volume_vol_window, min_periods=volume_vol_window).std(ddof=1)
    )
    volume_vol_21 = vol_std / vol_mean.replace(0.0, np.nan)

    return pd.DataFrame(
        {
            "pv_corr_21": pv_corr,
            "volume_vol_21": volume_vol_21,
        },
        index=panel.index,
    )
