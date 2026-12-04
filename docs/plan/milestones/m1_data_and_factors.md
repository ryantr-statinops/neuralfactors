# Milestone 1: Data Pipeline & Causal Factors (Week 1)

**Goal:** Build point-in-time market data ingestion, purged walk-forward splitting, and causal asset-level factors matching `configs/dataset.yaml` and `configs/factors.yaml`.

---

## Tasks

- [ ] **M1.1 Data Loader (`src/neuralfactor/data/loader.py`):**
  - Load OHLCV for `universe.tickers` (`SPY, QQQ, IWM, XLF, XLE, XLK, TLT, GLD, EEM`).
  - Enforce `MultiIndex ["date", "ticker"]` contract ([data_schema.md](../../dev/contracts/data_schema.md)).
  - Compute forward log-returns for `horizon_days: 5`.
- [ ] **M1.2 Purged Splitter (`src/neuralfactor/data/splitter.py`):**
  - Implement `PurgedGroupTimeSeriesSplit` with `train_days: 756`, `test_days: 126`, `purge_days >= 5`, `embargo_days: 10`.
  - Raise `ValueError` if `purge_days < horizon_days`.
- [ ] **M1.3 Asset Factors (`src/neuralfactor/factors/technical.py`, `liquidity.py`):**
  - Implement `momentum_12_1`, `momentum_3m`, `realized_vol_21`, `reversal_5`, `amihud_21`, `turnover_21`.
  - Apply cross-sectional z-score per timestamp $t$ and `clip_sigma: 3.0`.
- [ ] **M1.4 Leakage & Unit Tests (`tests/`):**
  - Future-price perturbation invariance test for all 6 asset factors.
  - Purge/embargo gap assertion across all generated folds.
- [ ] **M1.5 Tracking & Stage 1 Visualization (`src/neuralfactor/tracking/`, `viz/data.py`):**
  - Implement `ExperimentLogger` + `NullLogger` fallback (`configs/tracking.yaml`).
  - Plot purged walk-forward fold timeline, factor NaN/z-score distributions, and correlation heatmap.

---

## Go/No-Go Gate (M1)

1. `uv run pytest` passes 100% including causal perturbation and split-gap tests.
2. `uv run ruff check .` and `uv run black --check .` pass with zero warnings.
3. No `NaN` values remain in processed factor panel after warmup window.
