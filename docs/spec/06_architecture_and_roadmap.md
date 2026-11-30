# Module 06: Architecture & Roadmap

## Model Wiring

NeuralFactor combines explicit feature crosses with context-dependent modulation:

```
Asset Factors (X_it) ──────┐
                           ▼
Macro Context (Z_t) ───► [FiLM Gate] ──► [Modulated Factors]
                                               │
                ┌──────────────────────────────┴──────────────────────────────┐
                ▼                                                             ▼
     [Explicit Cross Layers]                                        [Non-Linear Deep MLP]
  (Captures x_0 * x_l crosses)                                    (Learns deep representations)
                │                                                             │
                └──────────────────────────────┬──────────────────────────────┘
                                               ▼
                                        [Concatenation]
                                               ▼
                                   [Cross-Sectional IC Head]
                                               ▼
                                      Alpha Score \hat{r}
```

## Repository Structure

```text
neuralfactor/
├── configs/
│   ├── dataset.yaml            # Universe definitions & dates
│   ├── factors.yaml            # Factor formulas & parameters
│   ├── model.yaml              # Hyperparameters (DCN + FiLM)
│   └── backtest.yaml           # Cost model & rebalance cadence
├── data/                       # Local storage (raw/processed, gitignored)
├── docs/
│   ├── neuralfactor_proposal.md # Consolidated document
│   └── spec/                   # Modular specifications
│       ├── README.md           # Spec index & system diagram
│       ├── 01_interaction_discovery.md
│       ├── 02_conditional_intelligence.md
│       ├── 03_cross_sectional_ranking.md
│       ├── 04_portfolio_engine.md
│       ├── 05_quant_traps_and_validation.md
│       └── 06_architecture_and_roadmap.md
├── notebooks/                  # EDA & tear sheets
├── src/neuralfactor/
│   ├── data/                   # Loaders, splitters, datasets
│   ├── factors/                # Factor calculators & context engine
│   ├── models/                 # PyTorch modules (DCN, FiLM, losses)
│   ├── engine/                 # Ranking and discovery tools
│   └── backtest/               # Execution & performance tracking
├── tests/
├── train.py
├── evaluate.py
└── backtest.py
```

## 6-Week Implementation Roadmap

- **Week 1: Data Pipeline & Point-in-Time Alignment**
  - Download liquid universe data (e.g. S&P 500 or liquid sector ETFs).
  - Implement baseline factor calculations (momentum, volatility, illiquidity).
  - Build `PurgedGroupTimeSeriesSplit` to eliminate leakage.
- **Week 2: PyTorch Infrastructure & Baselines**
  - Implement cross-sectional `Dataset` and `DataLoader`.
  - Train OLS / Ridge baseline and plain MLP benchmark.
  - Implement differentiable Spearman IC loss.
- **Week 3: Module 02 - FiLM Context Conditioning**
  - Ingest macro/regime features ($Z_t$).
  - Implement FiLM conditioning module to scale factor weights dynamically.
- **Week 4: Modules 01 & 03 - Discovery & Ranking Engine**
  - Implement explicit cross network layers.
  - Extract second-order interaction weights and interaction heatmaps.
  - Track out-of-sample IC progression.
- **Week 5: Module 04 - Vectorized Backtest Engine**
  - Build quantile spread simulator.
  - Apply transaction fee and slippage models.
  - Measure decay under turnover penalties.
- **Week 6: Ablation Studies & Documentation**
  - Run comparative ablation: Linear vs MLP vs DCN vs DCN+FiLM.
  - Validate out-of-sample economic significance.
