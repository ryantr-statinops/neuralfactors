# 6-Week Execution Roadmap

Detailed task sequencing derived from [docs/spec/06_architecture_and_roadmap.md](../spec/06_architecture_and_roadmap.md).

```mermaid
flowchart LR
    M1["M1 (W1): Data & Causal Factors"] --> M2["M2 (W2-W3): Dataset, Baselines & FiLM"]
    M2 --> M3["M3 (W4): DCN-v2 & Soft-Rank"]
    M3 --> M4["M4 (W5-W6): QP Backtest & Ablations"]
```

---

## Week-by-Week Deliverables

| Week | Milestone | Modules (`src/poc/`, `src/application/`) | Primary Deliverable |
|---|---|---|---|
| **Week 1** | M1 | `poc/data/loader.py`, `poc/data/splitter.py`, `poc/factors/technical.py`, `poc/factors/liquidity.py`, `poc/tracking/mlflow_logger.py`, `poc/viz/data.py` | Clean ETF panel + verified purged splits + causal asset factors + MLflow logger & split/factor charts |
| **Week 2** | M2 | `poc/data/dataset.py`, `poc/models/losses.py` (Pearson), `poc/models/baselines.py`, `poc/evaluation/trainer.py` | `CrossSectionalDataset` + OLS/Ridge & MLP benchmarks |
| **Week 3** | M2 | `poc/factors/context.py`, `poc/models/film.py`, `poc/viz/training.py` | Causal macro $Z_t$ + FiLM context gating + training & $\gamma/\beta$ charts |
| **Week 4** | M3 | `poc/models/dcn.py`, `poc/models/net.py`, `poc/models/losses.py` (Spearman), `poc/evaluation/discovery.py`, `application/sdk/ranking.py`, `poc/viz/interactions.py` | Full `NeuralFactorNet` + 2nd-order interaction heatmaps & OOS IC charts |
| **Week 5** | M4 | `poc/backtest/portfolio.py`, `poc/backtest/metrics.py`, `poc/viz/backtest.py` | Cost-penalized QP optimizer + net-of-cost tearsheets |
| **Week 6** | M4 | `poc/evaluation/evaluator.py`, `application/cli/main.py`, `application/sdk/`, `application/api/`, `docs/plan/research_log/` | Comparative ablation (`A0`–`A4`), artifact serving, & interpretability pruning decision |
