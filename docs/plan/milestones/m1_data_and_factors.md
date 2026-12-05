# Milestone 1: Data Pipeline & Causal Factors (Week 1)

**Goal:** Build point-in-time market data ingestion, purged walk-forward splitting, and causal asset-level factors matching `configs/dataset.yaml` and `configs/factors.yaml`.

---

## Tasks

- [x] **M1.1 Data Loader (`src/poc/data/loader.py`):**
  - Load OHLCV for `universe.tickers` (`SPY, QQQ, IWM, XLF, XLE, XLK, TLT, GLD, EEM`).
  - Enforce `MultiIndex ["date", "ticker"]` contract ([data_schema.md](../../dev/contracts/data_schema.md)).
  - Compute forward log-returns for `horizon_days: 5`.
- [x] **M1.2 Purged Splitter (`src/poc/data/splitter.py`):**
  - Implement `PurgedGroupTimeSeriesSplit` with `train_days: 756`, `test_days: 126`, `purge_days >= 5`, `embargo_days: 10`.
  - Raise `ValueError` if `purge_days < horizon_days`.
- [x] **M1.3 Asset Factors (`src/poc/factors/{technical,volatility,liquidity,cross_asset,registry}.py`):**
  - Implement 21 causal OHLCV & cross-asset factors (`momentum_*`, candlestick Alpha158, `garman_klass_vol_21`, `downside_vol_21`, `skew_21`, `max_drawdown_63`, `amihud_21`, `turnover_21`, `pv_corr_21`, `volume_vol_21`, `beta_spy_63`, `idio_vol_63`, `corr_tlt_63`) documented in [factor_catalog.md](../../dev/contracts/factor_catalog.md).
  - Apply cross-sectional z-score per timestamp $t$ and `clip_sigma: 3.0`.
- [x] **M1.4 Leakage & Unit Tests (`tests/`):**
  - Future-price perturbation invariance test for all 21 asset factors and 5 context variables.
  - Purge/embargo gap assertion across all generated folds.
- [x] **M1.5 Tracking & Stage 1 Visualization (`src/poc/tracking/`, `viz/data.py`):**
  - Implement `ExperimentLogger` + `NullLogger` fallback (`configs/tracking.yaml`).
  - Plot purged walk-forward fold timeline, factor NaN/z-score distributions, and correlation heatmap.

---

## Go/No-Go Gate (M1)

1. `uv run pytest` passes 100% including causal perturbation and split-gap tests.
2. `uv run ruff check .` and `uv run black --check .` pass with zero warnings.
3. No `NaN` values remain in processed factor panel after warmup window.
