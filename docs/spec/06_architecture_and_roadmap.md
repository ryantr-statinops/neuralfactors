# Module 06: Architecture & Implementation Roadmap

## Model Topology & Interpretability Boundary

NeuralFactor integrates explicit bilinear feature crossing with dynamic context gating and an optional deep residual branch.

![NeuralFactor Model Topology](../assets/model_topology.drawio.svg)

### Interpretability Boundaries
To maintain clarity regarding model interpretability:
1. **Interpretable Stream (DCN-v2):** Cross layers compute $x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l$. The weight matrices $W_l$ and second-order cross derivatives $\frac{\partial^2 \hat{r}}{\partial f_a \partial f_b}$ can be directly inspected and visualized as interaction matrices.
2. **Residual Stream (Deep MLP):** Absorbs high-order non-linearities that explicit bilinear crosses miss.
3. **Ablation Protocol:** During testing, the architecture is evaluated with and without the Deep MLP branch. If the MLP branch fails to improve out-of-sample IC after trading costs, it is pruned, leaving a fully interpretable model.

---

## Codebase Layout

```text
neuralfactor/
├── .github/workflows/          # CI pipelines (GitHub Actions with setup-uv)
├── .agents/                    # Multi-agent roles, rules, and workflows
├── configs/
│   ├── dataset.yaml            # Universe definitions, dates, splits
│   ├── factors.yaml            # Factor formula list and lookbacks
│   ├── model.yaml              # Hyperparameters (DCN depth, FiLM hidden dim)
│   ├── backtest.yaml           # Fee model, rebalance cadence, limits
│   └── tracking.yaml           # MLflow tracking URI and viz export defaults
├── data/                       # Local raw/processed data (gitignored)
├── docs/
│   ├── README.md               # Core proposal & documentation map
│   ├── assets/                 # System & module diagrams (.drawio.svg)
│   ├── spec/                   # Modular technical specifications
│   │   ├── README.md           # Spec overview, mapping table & reading order
│   │   ├── 01_factor_interactions.md
│   │   ├── 02_regime_conditioning.md
│   │   ├── 03_cross_sectional_ranking.md
│   │   ├── 04_portfolio_optimization.md
│   │   ├── 05_validation_and_leakage.md
│   │   └── 06_architecture_and_roadmap.md
│   ├── dev/                    # Architecture DAG, data/tensor contracts, runbooks
│   └── plan/                   # Roadmap, milestone gates, ADRs, research log
├── notebooks/                  # Interactive analysis and backtest tear sheets
├── src/
│   ├── poc/                          # Layer 1: Proof of Concept & Research Core
│   │   ├── data/
│   │   │   ├── schema.py             # Canonical market/factor DataFrame schema
│   │   │   ├── adapters/             # Data-agnostic input adapters (DataFrame, etc.)
│   │   │   ├── loader.py             # Ingestion from data providers
│   │   │   ├── splitter.py           # Purged & embargoed time-series split
│   │   │   └── dataset.py            # PyTorch cross-sectional dataset & dataloader
│   │   ├── factors/
│   │   │   ├── technical.py          # Momentum, volatility, reversal
│   │   │   ├── liquidity.py          # Amihud illiquidity, turnover ratio
│   │   │   ├── normalizer.py         # Cross-sectional z-score & sigma clipping
│   │   │   └── context.py            # Point-in-time macro and regime variables
│   │   ├── models/
│   │   │   ├── baselines.py          # OLS/Ridge & MLP baseline models (A0, A1)
│   │   │   ├── dcn.py                # Explicit bilinear cross network layers
│   │   │   ├── film.py               # Feature-wise linear modulation
│   │   │   ├── net.py                # Composite NeuralFactor model architecture
│   │   │   └── losses.py             # Pearson correlation & soft-rank Spearman losses
│   │   ├── evaluation/
│   │   │   ├── discovery.py          # Second-order interaction matrix extraction
│   │   │   ├── trainer.py            # Purged walk-forward training runner
│   │   │   └── evaluator.py          # OOS IC & ablation evaluation runner
│   │   ├── backtest/
│   │   │   ├── portfolio.py          # Turnover-penalized convex optimizer
│   │   │   └── metrics.py            # Sharpe, IC, Rank IC, Drawdown, Turnover
│   │   ├── artifacts/
│   │   │   └── serialization.py      # Versioned artifact & normalizer bundle I/O
│   │   ├── tracking/
│   │   │   └── mlflow_logger.py      # Optional MLflow logger with NullLogger fallback
│   │   └── viz/
│   │       ├── data.py               # Purged split timeline and factor diagnostics
│   │       ├── training.py           # Learning curves, macro Z_t, FiLM diagnostics
│   │       ├── interactions.py       # 2nd-order DCN heatmaps and OOS IC charts
│   │       └── backtest.py           # Net-of-cost equity, breakeven, and weights
│   └── application/                  # Layer 2: Applications built on top of poc
│       ├── sdk/
│       │   ├── engine.py             # AlphaEngine SDK (from_pretrained, predict)
│       │   ├── ranking.py            # Cross-sectional rank & percentile conversion
│       │   ├── confidence.py         # Calibrated prediction confidence estimator
│       │   └── signals.py            # Score-to-signal rules (LONG/SHORT/NEUTRAL)
│       ├── cli/
│       │   └── main.py               # Unified neuralfactor CLI entrypoint
│       └── api/                      # Optional FastAPI serving layer
├── tests/                            # Structured test suite (unit, invariants, poc, integration, application)
│   ├── unit/                         # Fast unit tests for poc/{data,factors,models}
│   ├── invariants/                   # Quant invariants (purged CV, portfolio constraints, no-lookahead)
│   ├── poc/                          # E2E research, discovery, backtest, tracking, viz tests
│   ├── integration/                  # Configs, architecture boundaries, artifact roundtrip
│   └── application/                  # Tests for application/{sdk,cli,api}
├── Dockerfile                  # Containerized research & training environment
├── docker-compose.yml          # Container orchestration (dev, test, jupyter, mlflow)
├── pyproject.toml              # PEP 621 build configuration and tool options
├── uv.lock                     # Deterministic dependency lockfile
├── train.py                    # Model training entrypoint
├── evaluate.py                 # Out-of-sample IC & interaction evaluation
└── backtest.py                 # Vectorized portfolio simulation
```

---

## 6-Week Implementation Roadmap

> Detailed task checklists, Go/No-Go milestone gates, and developer contracts live in [docs/plan/milestones/](../plan/milestones/README.md) and [docs/dev/contracts/](../dev/contracts/README.md).

- **Week 1: Data Pipeline & Environment Setup**
  - Initialize reproducible virtual environment using `uv` and `Dockerfile`.
  - Download liquid ETF universe data (SPY, QQQ, IWM, sector ETFs).
  - Compute initial factor set (Momentum, Realized Volatility, Amihud illiquidity).
  - Implement `PurgedGroupTimeSeriesSplit` with point-in-time validation checks.
- **Week 2: PyTorch Infrastructure & Baselines**
  - Implement custom `CrossSectionalDataset` and `DataLoader`.
  - Establish OLS / Ridge linear regression and baseline MLP benchmarks.
  - Implement differentiable Pearson correlation loss.
- **Week 3: Module 02 - FiLM Context Conditioning**
  - Ingest causal macro context variables ($Z_t$).
  - Implement FiLM layer to condition factor weights dynamically.
- **Week 4: Modules 01 & 03 - Cross Layers & Ranking Engine**
  - Implement explicit bilinear cross layers (DCN-v2).
  - Extract second-order interaction weights and plot interaction heatmaps.
  - Implement differentiable soft-rank Spearman loss.
- **Week 5: Module 04 - Portfolio Optimization Engine**
  - Implement turnover- and cost-penalized portfolio optimizer using QP.
  - Add fee/slippage models and dollar-neutrality constraints.
  - Generate backtest tearsheets (Sharpe, Drawdown, Turnover).
- **Week 6: Ablation Studies & Documentation**
  - Run comparative ablation: Linear vs MLP vs DCN vs DCN+FiLM.
  - Validate out-of-sample economic significance post-costs.
