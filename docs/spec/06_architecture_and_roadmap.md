# Module 06: Architecture & Implementation Roadmap

## Model Topology & Interpretability Boundary

NeuralFactor integrates explicit bilinear feature crossing with dynamic context gating and deep residual learning.

```
Asset Factors (X_it) ──────┐
                           ▼
Macro Context (Z_t) ───► [FiLM Gate] ──► [Modulated Factors]
                                               │
                ┌──────────────────────────────┴──────────────────────────────┐
                ▼                                                             ▼
   [Explicit Cross Network (DCN)]                                  [Deep Non-Linear MLP]
      (White-Box Interpretability)                                (Residual Feature Extraction)
  • Explicit bilinear degree-2/3 terms                         • Learns high-order non-linearities
  • Weight matrix W_l directly readable                        • Black-box representation capacity
                │                                                             │
                └──────────────────────────────┬──────────────────────────────┘
                                               ▼
                                  [Concatenation / Fusion Layer]
                                               ▼
                                  [Cross-Sectional IC Rank Head]
                                               ▼
                                    Alpha Score \hat{r}
```

### Explaining the Interpretability Tradeoff
To prevent misleading claims regarding "white-box deep learning", NeuralFactor explicitly separates model functions:
1. **White-Box Discovery Stream (DCN-v2):** The explicit cross layers compute $x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l$. The weight matrices $W_l$ and second-order gradient attributions $\frac{\partial^2 \hat{r}}{\partial f_a \partial f_b}$ can be directly inspected, visualized as heatmaps, and understood by quant researchers.
2. **Residual Black-Box Stream (Deep MLP):** The deep MLP branch absorbs residual non-linearities that explicit bilinear crosses miss.
3. **Ablation Protocol:** During evaluation, the network is systematically evaluated with and without the Deep MLP branch. If the MLP branch fails to improve out-of-sample IC after transaction costs, it can be pruned entirely, leaving a fully interpretable model.

---

## Codebase Layout

```text
neuralfactor/
├── configs/
│   ├── dataset.yaml            # Universe definitions, dates, splits
│   ├── factors.yaml            # Factor formula list and lookbacks
│   ├── model.yaml              # Hyperparameters (DCN depth, FiLM hidden dim)
│   └── backtest.yaml           # Fee model, rebalance cadence, limits
├── data/                       # Local raw/processed data (gitignored)
├── docs/
│   ├── README.md               # Core proposal & research motivations
│   └── spec/                   # Modular technical specifications
│       ├── README.md           # Spec overview, mapping table & reading order
│       ├── 01_interaction_discovery.md
│       ├── 02_conditional_intelligence.md
│       ├── 03_cross_sectional_ranking.md
│       ├── 04_portfolio_engine.md
│       ├── 05_quant_traps_and_validation.md
│       └── 06_architecture_and_roadmap.md
├── notebooks/                  # Interactive analysis and backtest tear sheets
├── src/neuralfactor/
│   ├── data/
│   │   ├── loader.py           # Ingestion from data providers
│   │   ├── splitter.py         # Purged & embargoed time-series split
│   │   └── dataset.py          # PyTorch cross-sectional dataset & dataloader
│   ├── factors/
│   │   ├── technical.py        # Momentum, volatility, reversal
│   │   ├── liquidity.py        # Amihud illiquidity, turnover ratio
│   │   └── context.py          # Point-in-time macro and regime variables
│   ├── models/
│   │   ├── dcn.py              # Explicit bilinear cross network layers
│   │   ├── film.py             # Feature-wise linear modulation
│   │   ├── net.py              # Composite NeuralFactor model architecture
│   │   └── losses.py           # Pearson correlation & soft-rank Spearman losses
│   ├── engine/
│   │   ├── discovery.py        # Second-order interaction matrix extraction
│   │   └── ranking.py          # Cross-sectional inference & scoring
│   └── backtest/
│       ├── portfolio.py        # Turnover-penalized convex optimizer
│       └── metrics.py          # Sharpe, IC, Rank IC, Drawdown, Turnover
├── tests/                      # Automated unit tests and leakage guards
├── train.py                    # Model training entrypoint
├── evaluate.py                 # Out-of-sample IC & interaction evaluation
└── backtest.py                 # Vectorized portfolio simulation
```

---

## 6-Week Implementation Roadmap

- **Week 1: Data Pipeline & Point-in-Time Alignment**
  - Download liquid ETF universe data (SPY, QQQ, IWM, sector ETFs).
  - Compute initial factor set (Momentum, Realized Volatility, Amihud illiquidity).
  - Implement `PurgedGroupTimeSeriesSplit` with point-in-time checks.
- **Week 2: PyTorch Infrastructure & Baselines**
  - Implement custom `CrossSectionalDataset` and `DataLoader`.
  - Establish OLS / Ridge linear regression and baseline MLP benchmarks.
  - Implement differentiable Pearson correlation loss.
- **Week 3: Module 02 - FiLM Context Conditioning**
  - Ingest strictly causal macro context variables ($Z_t$).
  - Implement FiLM layer to condition factor weights dynamically.
- **Week 4: Modules 01 & 03 - Discovery & Ranking Engine**
  - Implement explicit bilinear cross layers.
  - Extract second-order interaction weights and plot discovery heatmaps.
  - Implement differentiable soft-rank Spearman loss.
- **Week 5: Module 04 - Vectorized Backtest Engine**
  - Implement turnover- and cost-penalized portfolio optimizer.
  - Add realistic fee/slippage models and dollar-neutrality constraints.
  - Generate full backtest tearsheets (Sharpe, Drawdown, Turnover).
- **Week 6: Ablation Studies & Documentation**
  - Run comparative ablation: Linear vs MLP vs DCN vs DCN+FiLM.
  - Validate out-of-sample economic significance post-costs.
