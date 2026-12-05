# Training and Backtest Flow

End-to-end runtime pipeline connecting configuration, causal feature generation, purged walk-forward training, and net-of-cost portfolio simulation.

```mermaid
flowchart LR
    A["configs/*.yaml"] --> B["loader.py: Raw OHLCV & Macro"]
    B --> C["technical.py / liquidity.py / context.py: Causal X_t, Z_t"]
    C --> D["splitter.py: Purged + Embargoed Folds"]
    D --> E["dataset.py: Cross-Sectional Batches"]
    E --> F["evaluation/trainer.py: NeuralFactorNet + IC/Spearman Loss"]
    F --> G["evaluation/evaluator.py + discovery.py: OOS IC, Interactions"]
    G --> H["backtest/portfolio.py: Cost-Penalized QP"]
    H --> I["backtest/metrics.py: Net Sharpe, Turnover, Breakeven Cost"]
    D -.-> V["viz/*.py + tracking/mlflow_logger.py"]
    F -.-> A_OUT["artifacts/serialization.py: ArtifactBundle"]
    F -.-> V
    G -.-> V
    I -.-> V
```

---

## Stage Breakdown

1. **Ingestion & Alignment (`data/loader.py`):**
   - Loads universe defined in `configs/dataset.yaml` (`universe.tickers`, `start`, `end`, `frequency`).
   - Aligns trading calendars without forward-filling future observations across delisted/missing boundaries.
2. **Causal Feature & Context Construction (`factors/*.py`):**
   - Computes asset-level factors $X_{i,t}$ using strictly `[t - W, t]` windows (`configs/factors.yaml`).
   - Computes macro/regime context $Z_t$ (`realized_vol_regime`, `yield_curve_slope`, `liquidity_stress`) over `[t - W, t]`.
   - Applies cross-sectional z-score normalization and `clip_sigma: 3.0` per timestamp $t$.
3. **Walk-Forward Splitting (`data/splitter.py`):**
   - Generates fold indices with `train_days: 756`, `test_days: 126`, `purge_days >= horizon_days (5)`, and `embargo_days: 10`.
4. **Model Training (`poc/evaluation/trainer.py` -> `poc/models/`):**
   - `CrossSectionalDataset` yields cross-sections at date $t$ (`batch_size: 1` cross-section per step).
   - `NeuralFactorNet` combines FiLM modulation (`film.py`), DCN-v2 cross layers (`dcn.py`), and optional MLP residual branch.
   - Optimizes `soft_rank_spearman` (or `pearson_ic`) with early stopping (`early_stopping_patience: 10`).
5. **Evaluation & Discovery (`poc/evaluation/evaluator.py`, `discovery.py`):**
   - Computes OOS IC / Rank IC across test folds.
   - Extracts second-order interaction matrices $\frac{\partial^2 \hat{r}}{\partial f_a \partial f_b}$ (`discovery.py`).
6. **Portfolio Simulation (`poc/backtest/`):**
   - Rebalances on `W-FRI` cadence (`configs/backtest.yaml`).
   - Solves turnover- and cost-penalized QP (`portfolio.py`) using `fee_bps` + `slippage_bps`.
   - Reports net-of-cost `sharpe`, `rank_ic`, `turnover`, `max_drawdown`, and `breakeven_cost` (`metrics.py`).
7. **Artifact Export (`poc/artifacts/serialization.py`):**
   - Persists `weights.pt`, `metadata.json`, and calibrated `ConfidenceEstimator` state (`poc/artifacts/confidence.py`) for downstream consumption by `application.sdk.AlphaEngine`.
