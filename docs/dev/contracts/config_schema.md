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

| Key Path | Type / Default | Consumed By | Notes |
|---|---|---|---|
| `asset_factors.momentum_12_1` | `lookback_days: 252, skip_days: 21` | `factors/technical.py` | 12-1 month momentum |
| `asset_factors.momentum_3m` | `lookback_days: 63` | `factors/technical.py` | 3-month momentum |
| `asset_factors.realized_vol_21` | `window_days: 21, annualization: 252` | `factors/technical.py` | Annualized realized vol |
| `asset_factors.reversal_5` | `lookback_days: 5` | `factors/technical.py` | Short-term reversal |
| `asset_factors.amihud_21` | `window_days: 21` | `factors/liquidity.py` | Amihud illiquidity |
| `asset_factors.turnover_21` | `window_days: 21` | `factors/liquidity.py` | Volume/turnover proxy |
| `context_factors.*` | `realized_vol_regime`, `yield_curve_slope`, `liquidity_stress` | `factors/context.py` | Strictly causal $[t-W, t]$ |
| `normalization.method` | `cross_sectional_zscore` | `factors/` | Per-timestamp $t$ only |
| `normalization.clip_sigma` | `float` (`3.0`) | `factors/` | Symmetric winsorization |

---

## 3. `configs/model.yaml`

| Key Path | Type / Default | Consumed By | Notes |
|---|---|---|---|
| `model.dcn.num_cross_layers` | `int` (`2`) | `models/dcn.py` | Depth $L$ of cross network |
| `model.dcn.cross_rank` | `int \| null` (`null`) | `models/dcn.py` | `null` = full-rank $W_l$ |
| `model.film.context_hidden_dims` | `list[int]` (`[32, 32]`) | `models/film.py` | MLP generating $\gamma(Z_t), \beta(Z_t)$ |
| `model.mlp.hidden_dims` | `list[int]` (`[128, 64]`) | `models/net.py` | Optional residual branch; `[]` disables MLP |
| `model.mlp.dropout` | `float` (`0.2`) | `models/net.py` | Residual dropout |
| `model.head` / `activation` | `rank_ic` / `gelu` | `models/net.py` | Output head & nonlinearity |
| `loss.name` / `temperature` | `soft_rank_spearman` / `0.1` | `models/losses.py` | Alternative: `pearson_ic` |
| `training.*` | `epochs: 100`, `batch_size: 1`, `lr: 1e-3`, `seed: 42`, `device: auto` | `train.py` | `batch_size: 1` = 1 cross-section per step |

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
