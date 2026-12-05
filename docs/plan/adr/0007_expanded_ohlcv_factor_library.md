# ADR-0007: Expanded OHLCV & Cross-Asset Factor Library for ETF PoC

- **Status:** `Accepted`
- **Date:** 2026-12-05

## Context

The initial NeuralFactor PoC defined 6 asset-level factors (`momentum_12_1`, `momentum_3m`, `realized_vol_21`, `reversal_5`, `amihud_21`, `turnover_21`) and 3 macro context variables (`realized_vol_regime`, `yield_curve_slope`, `liquidity_stress`). While those cover the top three empirical pillars identified by Gu, Kelly & Xiu (2020) — price trends, liquidity, and volatility — they omit OHLC range/candlestick microstructure (Qlib Alpha158 / WorldQuant 101 Alphas), tail-risk descriptors (Garman-Klass, downside volatility, skewness, drawdown), and cross-asset sensitivities (rolling market beta, idiosyncratic volatility, bond correlation).

At the same time, the PoC universe (`configs/dataset.yaml`) consists of **9 liquid ETFs** with daily OHLCV bars and no corporate financial statements.

## Decision

1. **Expand to 21 causal OHLCV & Cross-Asset factors + 5 causal context variables** documented in [factor_catalog.md](../../dev/contracts/factor_catalog.md):
   - `poc/factors/technical.py`: add `momentum_1m`, `dist_high_252`, `ma_ratio_21`, `intraday_ret`, `klen`, `close_pos`.
   - `poc/factors/volatility.py`: add `garman_klass_vol_21`, `downside_vol_21`, `skew_21`, `max_drawdown_63`.
   - `poc/factors/liquidity.py`: add `pv_corr_21`, `volume_vol_21`.
   - `poc/factors/cross_asset.py`: add `beta_spy_63`, `idio_vol_63`, `corr_tlt_63`.
   - `poc/factors/context.py`: add `cross_sectional_dispersion`, `equity_bond_corr`.
2. **Preserve backward compatibility via `poc/factors/registry.py`:**
   - Existing per-module functions remain callable with unchanged default column contracts for legacy 6-factor artifacts.
   - `compute_factor_panel` selects and computes any requested subset of factors from `configs/factors.yaml` or an `ArtifactBundle`'s `factor_columns`.
3. **Defer fundamental/accounting factors** (MSCI Barra / AQR Value, Quality, Size) until an equity universe with point-in-time financial statements is onboarded (`ADR-0001`).

## Consequences

- **Positive:** Richer factor interaction space for DCN-v2 without introducing non-causal data or unaligned fundamental lags; seamless compatibility with existing saved model bundles.
- **Negative / Risk:** With $N = 9$ ETFs and $K = 21$ factors, cross-sectional dimensionality increases. Cross-sectional z-score normalization, L2 regularization, and correlation/ablation checks in M4.4 must verify whether expanded factors improve net-of-cost OOS Rank IC over the 6-factor baseline.
- **Enforcement:** Every new factor must pass backward-looking perturbation tests in `tests/unit/factors/` proving zero look-ahead leakage.
