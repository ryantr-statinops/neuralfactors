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

| Week | Milestone | Modules (`src/neuralfactor/`) | Primary Deliverable |
|---|---|---|---|
| **Week 1** | M1 | `data/loader.py`, `data/splitter.py`, `factors/technical.py`, `factors/liquidity.py`, `tracking/mlflow_logger.py`, `viz/data.py` | Clean ETF panel + verified purged splits + causal asset factors + MLflow logger & split/factor charts |
| **Week 2** | M2 | `data/dataset.py`, `models/losses.py` (Pearson), baseline scripts | `CrossSectionalDataset` + OLS/Ridge & MLP benchmarks |
| **Week 3** | M2 | `factors/context.py`, `models/film.py`, `viz/training.py` | Causal macro $Z_t$ + FiLM context gating + training & $\gamma/\beta$ charts |
| **Week 4** | M3 | `models/dcn.py`, `models/net.py`, `models/losses.py` (Spearman), `engine/discovery.py`, `engine/ranking.py`, `viz/interactions.py` | Full `NeuralFactorNet` + 2nd-order interaction heatmaps & OOS IC charts |
| **Week 5** | M4 | `backtest/portfolio.py`, `backtest/metrics.py`, `viz/backtest.py`, `backtest.py` | Cost-penalized QP optimizer + net-of-cost tearsheets |
| **Week 6** | M4 | `train.py`, `evaluate.py`, `backtest.py`, `docs/plan/research_log/` | Comparative ablation (`A0`–`A4`) + interpretability pruning decision |
