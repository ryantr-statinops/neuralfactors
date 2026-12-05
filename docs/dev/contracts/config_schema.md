# Config Schema Contract

Reference mapping for all YAML files in `configs/`. Code must consume these keys directly rather than duplicating defaults.

---

## 1. `configs/dataset.yaml`

| Key Path | Type / Default | Consumed By | Constraints |
|---|---|---|---|
| `universe.name` | `str` (`liquid_etfs`) | `data/loader.py` | Dataset identifier |
| `universe.tickers` | `list[str]` (9 ETFs) | `data/loader.py` | Non-empty list |
| `universe.start` / `end` | `str` / `null` | `data/loader.py` | ISO `YYYY-MM-DD`; `null` = latest |
| `universe.frequency` | `str` (`1d`) | `data/loader.py` | Sampling interval |
| `universe.price_field` | `str` (`adj_close`) | `data/loader.py`, `factors/` | Must exist in raw market schema |
| `labels.horizon_days` | `int` (`5`) | `data/loader.py`, `data/splitter.py` | Positive integer $H$ |
| `labels.return_type` | `str` (`log`) | `data/loader.py` | `log` or `simple` |
| `splits.scheme` | `str` (`purged_walk_forward`) | `data/splitter.py` | Must not be random/K-fold |
| `splits.train_days` | `int` (`756`) | `data/splitter.py` | ~3 trading years |
| `splits.test_days` | `int` (`126`) | `data/splitter.py` | ~6 trading months |
| `splits.purge_days` | `int` (`5`) | `data/splitter.py` | **Must satisfy `purge_days >= labels.horizon_days`** |
| `splits.embargo_days` | `int` (`10`) | `data/splitter.py` | Non-negative buffer |
| `paths.{raw,processed,context}` | `str` | `data/loader.py` | Gitignored directories |

---

## 2. `configs/factors.yaml`

Full mathematical definitions and quant citations live in [factor_catalog.md](factor_catalog.md).

| Key Path | Type / Default | Consumed By | Notes |
|---|---|---|---|
| `asset_factors.*` (Momentum/Trend) | `momentum_12_1`, `momentum_3m`, `momentum_1m`, `reversal_5`, `dist_high_252`, `ma_ratio_21` | `factors/technical.py`, `factors/registry.py` | Causal trend & reversal |
| `asset_factors.*` (Candlestick) | `intraday_ret`, `klen`, `close_pos` | `factors/technical.py`, `factors/registry.py` | Qlib Alpha158 / WQ 101 |
| `asset_factors.*` (Volatility/Tail) | `realized_vol_21`, `garman_klass_vol_21`, `downside_vol_21`, `skew_21`, `max_drawdown_63` | `factors/technical.py`, `factors/volatility.py` | Range vol & tail risk |
| `asset_factors.*` (Liquidity) | `amihud_21`, `turnover_21`, `pv_corr_21`, `volume_vol_21` | `factors/liquidity.py`, `factors/registry.py` | Illiquidity & volume-price |
| `asset_factors.*` (Cross-Asset) | `beta_spy_63`, `idio_vol_63`, `corr_tlt_63` | `factors/cross_asset.py`, `factors/registry.py` | Market beta, idio vol, bond corr |
| `context_factors.*` | `realized_vol_regime`, `yield_curve_slope`, `liquidity_stress`, `cross_sectional_dispersion`, `equity_bond_corr` | `factors/context.py`, `factors/registry.py` | Strictly causal $[t-W, t]$ |
| `normalization.method` | `cross_sectional_zscore` | `factors/normalizer.py` | Per-timestamp $t$ only |
| `normalization.clip_sigma` | `float` (`3.0`) | `factors/normalizer.py` | Symmetric winsorization |

---

## 3. `configs/model.yaml`

| Key Path | Type / Default | Consumed By | Notes |
|---|---|---|---|
| `model.dcn.num_cross_layers` | `int` (`2`) | `models/dcn.py` | Depth $L$ of cross network |
| `model.dcn.cross_rank` | `int \| null` (`6`) | `models/dcn.py` | Low-rank factorization (`null` = full-rank $W_l$) |
| `model.film.context_hidden_dims` | `list[int]` (`[32, 32]`) | `models/film.py` | MLP generating $\gamma(Z_t), \beta(Z_t)$ |
| `model.mlp.hidden_dims` | `list[int]` (`[64, 32]`) | `models/net.py` | Optional residual branch; `[]` disables MLP |
| `model.mlp.dropout` | `float` (`0.2`) | `models/net.py` | Residual dropout |
| `model.head` / `activation` | `rank_ic` / `gelu` | `models/net.py` | Output head & nonlinearity |
| `loss.name` / `temperature` | `soft_rank_spearman` / `0.1` | `models/losses.py` | Alternative: `pearson_ic` |
| `training.*` | `epochs: 100`, `batch_size: 8`, `lr: 1e-3`, `weight_decay: 5e-4`, `seed: 42`, `device: auto` | `evaluation/trainer.py` | `batch_size: 8` = 8 cross-sections per step |

---

## 4. `configs/backtest.yaml`

| Key Path | Type / Default | Consumed By | Notes |
|---|---|---|---|
| `rebalance.frequency` / `calendar` | `weekly` / `W-FRI` | `backtest/` | Rebalance schedule |
| `costs.fee_bps_liquid_etf` / `equity` / `slippage_bps` | `8` / `20` / `2` | `backtest/portfolio.py` | One-way friction bps |
| `optimizer.*` | `risk_aversion: 1.0`, `turnover_penalty: 0.5`, `max_leverage: 1.0`, `dollar_neutral: true`, `max_position: 0.20`, `long_only: false` | `backtest/portfolio.py` | QP objective & box/neutrality constraints |
| `metrics.annualization` / `report` | `252` / `[sharpe, rank_ic, turnover, max_drawdown, breakeven_cost]` | `backtest/metrics.py` | Mandatory net-of-cost metrics |

---

## 5. `configs/tracking.yaml`

| Key Path | Type / Default | Consumed By | Notes |
|---|---|---|---|
| `tracking.enabled` | `bool` (`true`) | `tracking/mlflow_logger.py` | Falls back to `NullLogger` when `false` |
| `tracking.backend` | `str` (`mlflow`) | `tracking/mlflow_logger.py` | Local MLflow tracking backend |
| `tracking.tracking_uri` | `str` (`sqlite:///experiments/mlflow.db`) | `tracking/mlflow_logger.py` | Gitignored local SQLite store |
| `tracking.artifact_location` | `str` (`experiments/mlartifacts`) | `tracking/mlflow_logger.py` | Gitignored artifact directory |
| `tracking.experiment_name` | `str` (`neuralfactor-mvp`) | `tracking/mlflow_logger.py` | Default MLflow experiment name |
| `tracking.log_system_metrics` | `bool` (`false`) | `tracking/mlflow_logger.py` | Disable noisy CPU/RAM polling by default |
| `viz.save_figures` / `dpi` / `format` | `true` / `150` / `png` | `viz/` | Figure export settings |
| `viz.output_dir` | `str` (`experiments/figures`) | `viz/` | Local figure export path |
