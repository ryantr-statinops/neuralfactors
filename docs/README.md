# NeuralFactor: Research Proposal

A PyTorch framework exploring non-linear financial factor interactions and regime-conditional alpha models.

| Documentation Branch | Index | Focus |
|---|---|---|
| **Specifications (`spec/`)** | [spec/README.md](spec/README.md) | Mathematical formulations, module I/O, and validation rules |
| **Developer Guide (`dev/`)** | [dev/README.md](dev/README.md) | Two-layer DAG, data/tensor/config contracts, setup & leakage runbooks |
| **Execution Plan (`plan/`)** | [plan/README.md](plan/README.md) | 6-week roadmap, milestone Go/No-Go gates, ADRs, and experiment logs |

---

## Two-Layer Codebase Architecture

NeuralFactor separates **research validation** from **downstream serving**:

| Layer | Package | Responsibility | Boundary Rule |
|---|---|---|---|
| **Layer 1: Research & PoC Core** | [`src/poc/`](../src/poc/README.md) | Data ingestion, causal factors, PyTorch models, walk-forward ablations, net-of-cost backtesting, artifact serialization, tracking, and diagnostic plots | Must **never** import `application` |
| **Layer 2: Application** | [`src/application/`](../src/application/README.md) | Reusable inference SDK (`AlphaEngine`), unified CLI (`neuralfactor`), and optional FastAPI serving (`POST /v1/alpha/predict`) | Depends strictly on `poc` |

See [module_dependency_graph.md](dev/architecture/module_dependency_graph.md) and [tests/README.md](../tests/README.md) for the enforced import DAG and 5-tier verification suite.

---

## 1. Problem Statement

Standard linear factor models assume factors are independent and additive:

```math
r_{i, t+1} = \alpha_i + \sum_{k=1}^K \beta_{i,k} \cdot f_{k,t} + \epsilon_{i, t+1}
```

In quantitative equity trading, this assumption breaks down in two fundamental ways:
1. **Factor interactions are non-linear:** High momentum with low volatility produces stable alpha, but high momentum with high volatility frequently suffers violent reversals. Capturing these interactions linearly requires manual product combinations that scale quadratically $O(K^2)$.
2. **Context dictates factor effectiveness:** Value factors can remain unrewarded for years under specific liquidity regimes, whereas momentum thrives in steady bull markets and breaks down during volatility spikes.

Instead of predicting next-day raw prices ($P_{t+1}$ from short-term OHLCV—a problem dominated by noise), NeuralFactor learns the non-linear relationship between cross-sectional factors and causal macro context:

```math
\hat{r}_{i, t+1} = f_\theta(X_{i, t}, Z_t)
```

where $X_{i, t}$ is the asset-level factor vector and $Z_t$ is the point-in-time macro/market context vector.

---

## 2. Module Specifications & Mapping

NeuralFactor is divided into four functional modules and two cross-cutting specifications:

| Module | Spec File (`docs/spec/`) | Core Responsibility |
|---|---|---|
| **Module 01: Factor Interactions** | [01_factor_interactions.md](spec/01_factor_interactions.md) | Bilinear feature crosses, 2nd-order interaction attribution |
| **Module 02: Regime Conditioning** | [02_regime_conditioning.md](spec/02_regime_conditioning.md) | FiLM context gating, point-in-time causal macro features |
| **Module 03: Cross-Sectional Ranking** | [03_cross_sectional_ranking.md](spec/03_cross_sectional_ranking.md) | Differentiable rank objectives (Pearson / Soft-Rank Spearman) |
| **Module 04: Portfolio Optimization** | [04_portfolio_optimization.md](spec/04_portfolio_optimization.md) | Cost-penalized Markowitz QP, turnover control, constraints |
| *Validation & Safeguards* | [05_validation_and_leakage.md](spec/05_validation_and_leakage.md) | Purged walk-forward split, survivorship bias defense, leakage guard |
| *System Architecture* | [06_architecture_and_roadmap.md](spec/06_architecture_and_roadmap.md) | PyTorch model wiring, codebase layout, and 6-week milestones |

---

## 3. Module Overview

### Module 01: Factor Interactions
Captures non-linear relationships between base factors.
- **Mechanism:** Explicit bilinear cross layers ($x_0 \odot (W_l x_l + b_l)$) combined with second-order gradient attribution $\frac{1}{N} \sum_i | \frac{\partial^2 \hat{r}_i}{\partial f_a \partial f_b} |$.
- **Outputs:** Interaction weight matrices, interaction heatmaps, and out-of-sample IC contributions.

### Module 02: Regime Conditioning
Dynamically adjusts factor sensitivities based on prevailing macro conditions.
- **Mechanism:** Feature-wise Linear Modulation (FiLM) where context network outputs scale ($\gamma(Z_t)$) and shift ($\beta(Z_t)$) parameters applied to asset factors:

```math
\tilde{X}_{i, t} = \gamma(Z_t) \odot X_{i, t} + \beta(Z_t)
```

- **Causal Rule:** $Z_t$ must use backward-looking rolling windows $[t-W, t]$ (e.g. 10Y-2Y spread, 21D realized volatility). No full-sample lookahead clustering is permitted.

### Module 03: Cross-Sectional Ranking
Generates cross-sectional alpha scores ($z$-scores) for universe assets at timestamp $t$.
- **Mechanism:** Direct optimization of differentiable rank correlation (Sample Pearson on normalized cross-sections or Soft-Rank Spearman with pairwise sigmoid relaxations), avoiding outlier distortion from MSE loss.

### Module 04: Portfolio Optimization
Converts alpha scores into target weights while accounting for trading frictions.
- **Mechanism:** Turnover- and cost-penalized convex quadratic programming:

```math
\max_{w} \left( w^T \hat{\alpha}_t - \frac{\lambda}{2} w^T \Sigma_t w - \sum_{i=1}^N C_{i, t} |\Delta w_i| - \kappa \|\Delta w\|_1 \right)
```

subject to dollar neutrality ($\sum w_i = 0$), leverage bounds, position limits (e.g. $\pm 5\%$), and factor neutrality.

---

## 4. Empirical Safeguards

1. **Survivorship Bias:** MVP research focuses on liquid broad-market and sector ETFs (SPY, QQQ, IWM, sector ETFs) with continuous histories. When evaluating individual equities, point-in-time constituent histories including delisted assets are required.
2. **Purged & Embargoed Cross-Validation:** Labels with $H$-day horizons purge overlapping samples and apply a 5–10 day post-test embargo buffer to prevent leakage.
3. **Net-of-Cost Evaluation:** All reported metrics incorporate realistic fee schedules (5–25 bps) and turnover penalties.
