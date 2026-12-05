"""Causal cross-asset risk sensitivity factors (rolling beta, idio vol, bond corr)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from poc.data.schema import validate_market_panel


def compute_cross_asset_factors(
    panel: pd.DataFrame,
    price_field: str = "adj_close",
    market_ticker: str = "SPY",
    bond_ticker: str = "TLT",
    window: int = 63,
    annualization: int = 252,
) -> pd.DataFrame:
    """Compute causal rolling market beta, idiosyncratic volatility, and bond correlation.

    Returns a DataFrame indexed by `["date", "ticker"]` with columns:
    `["beta_spy_63", "idio_vol_63", "corr_tlt_63"]`.

    Notes:
    - If `market_ticker` is absent from `panel`, falls back to the equal-weighted
      cross-sectional mean return as the market proxy.
    - If `bond_ticker` is absent from `panel`, `corr_tlt_63` defaults to 0.0 after warmup.

    References:
    - Fama & French (1992) / MSCI Barra for rolling market beta.
    - Ang et al. (2006) & Gu, Kelly & Xiu (2020) for idiosyncratic volatility.
    """
    validate_market_panel(panel, required_columns=(price_field,))
    prices = panel[price_field]
    daily_ret = np.log(prices / prices.groupby(level="ticker", group_keys=False).shift(1))

    ret_wide = daily_ret.unstack(level="ticker").sort_index()
    if market_ticker in ret_wide.columns:
        mkt_ret = ret_wide[market_ticker]
    else:
        mkt_ret = ret_wide.mean(axis=1)

    mkt_var = mkt_ret.rolling(window=window, min_periods=window).var(ddof=1)
    safe_mkt_var = mkt_var.replace(0.0, np.nan)

    beta_wide = pd.DataFrame(np.nan, index=ret_wide.index, columns=ret_wide.columns, dtype=float)
    idio_wide = pd.DataFrame(np.nan, index=ret_wide.index, columns=ret_wide.columns, dtype=float)
    corr_tlt_wide = pd.DataFrame(
        np.nan, index=ret_wide.index, columns=ret_wide.columns, dtype=float
    )

    has_bond = bond_ticker in ret_wide.columns
    bond_ret = ret_wide[bond_ticker] if has_bond else None

    for ticker in ret_wide.columns:
        asset_ret = ret_wide[ticker]
        cov_mkt = asset_ret.rolling(window=window, min_periods=window).cov(mkt_ret)
        beta = cov_mkt / safe_mkt_var
        asset_var = asset_ret.rolling(window=window, min_periods=window).var(ddof=1)
        resid_var = (asset_var - (beta**2) * mkt_var).clip(lower=0.0)

        beta_wide[ticker] = beta
        idio_wide[ticker] = np.sqrt(resid_var) * np.sqrt(annualization)
        if has_bond:
            corr_tlt_wide[ticker] = asset_ret.rolling(window=window, min_periods=window).corr(
                bond_ret
            )
        else:
            # Preserve warmup NaNs for first `window` dates, 0.0 afterwards
            valid_mask = asset_var.notna()
            corr_tlt_wide[ticker] = np.where(valid_mask, 0.0, np.nan)

    out = pd.DataFrame(
        {
            "beta_spy_63": beta_wide.stack(future_stack=True),
            "idio_vol_63": idio_wide.stack(future_stack=True),
            "corr_tlt_63": corr_tlt_wide.stack(future_stack=True),
        }
    )
    out.index.names = ["date", "ticker"]
    return out.reindex(panel.index)
