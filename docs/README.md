# NeuralFactor: Concept & Proposal

Research engine exploring non-linear financial factor interactions and regime-conditional alpha models.

---

## 1. Why NeuralFactor?

Standard factor models (e.g. Fama-French, Carhart, linear cross-sectional regressions) assume factors act linearly and additively:

```math
r_{i, t+1} = \alpha_i + \sum_{k=1}^K \beta_{i,k} \cdot f_{k,t} + \epsilon_{i, t+1}
```

In real financial markets, this assumption breaks down in two fundamental ways:
1. **Factor interactions are non-linear:** High momentum alone often exhibits severe tail risk or sudden reversion. However, high momentum combined with low volatility and high liquidity produces an entirely different, more resilient alpha distribution.
2. **Context dictates factor effectiveness:** Value factors can remain unrewarded for extended periods under certain liquidity regimes, whereas momentum thrives in steady bull markets and suffers violent drawdowns during regime shifts.

Rather than predicting next-day raw prices ($P_{t+1}$ from short-term OHLCV—a problem dominated by noise), NeuralFactor focuses on learning the non-linear surface where asset factors interact conditionally under point-in-time macro regimes:

```math
\hat{r}_{i, t+1} = f_\theta(X_{i, t}, Z_t)
```

where $X_{i, t}$ is the asset-level factor vector and $Z_t$ is the causal macro/market context vector.

---

## 2. Core Modules & Cross-Reference Mapping

NeuralFactor is structured into four functional modules and two cross-cutting architectural specifications.

| Concept Module (`docs/README.md`) | Spec Document (`docs/spec/`) | Scope & Core Responsibility |
|---|---|---|
| **Module A: Factor Interaction Discovery** | [01_interaction_discovery.md](spec/01_interaction_discovery.md) | Explicit bilinear feature crosses, second-order gradient attribution |
| **Module B: Conditional Factor Intelligence** | [02_conditional_intelligence.md](spec/02_conditional_intelligence.md) | FiLM context gating, point-in-time regime feature formulation |
| **Module C: Neural Cross-Sectional Ranking** | [03_cross_sectional_ranking.md](spec/03_cross_sectional_ranking.md) | Differentiable rank objectives (Pearson / Soft-Rank Spearman) |
| **Module D: Neural Factor Portfolio Engine** | [04_portfolio_engine.md](spec/04_portfolio_engine.md) | Cost-penalized Markowitz optimization, turnover control, constraints |
| *Cross-Cutting: Quant Traps & Validation* | [05_quant_traps_and_validation.md](spec/05_quant_traps_and_validation.md) | Purged walk-forward split, survivorship bias defense, leakage guard |
| *Cross-Cutting: System Architecture* | [06_architecture_and_roadmap.md](spec/06_architecture_and_roadmap.md) | PyTorch model wiring, codebase layout, and 6-week milestones |

---

## 3. High-Level Summary of Modules

### Module A: Factor Interaction Discovery
Discovers which factor pairs or combinations generate predictive non-linear signals.
- **Mechanism:** Bilinear interaction layers ($x_0 \odot (W_l x_l + b_l)$) combined with second-order gradient attribution $\mathbb{E} [ | \frac{\partial^2 \hat{r}}{\partial f_a \partial f_b} | ]$.
- **Output:** Interaction strength heatmaps, ranked high-conviction interaction pairs, and out-of-sample IC contributions.

### Module B: Conditional Factor Intelligence
Uncovers under what market conditions factors perform or decay.
- **Mechanism:** Feature-wise Linear Modulation (FiLM) where context network outputs scale ($\gamma(Z_t)$) and shift ($\beta(Z_t)$) parameters applied to asset factors:

```math
\tilde{X}_{i, t} = \gamma(Z_t) \odot X_{i, t} + \beta(Z_t)
```

- **Strict Rule:** $Z_t$ must be strictly causal (backward-looking rolling windows $[t-W, t]$). No full-sample lookahead clustering is permitted.

### Module C: Neural Cross-Sectional Ranking
Generates cross-sectional alpha scores ($z$-scores) for universe assets at each timestamp $t$.
- **Mechanism:** Direct optimization of differentiable rank correlation (Sample Pearson on normalized cross-sections or Soft-Rank Spearman with pairwise sigmoid relaxations), avoiding outlier distortion inherent in MSE regression.

### Module D: Neural Factor Portfolio Engine
Translates alpha rankings into executable portfolio weights while managing market frictions and risk.
- **Mechanism:** Turnover- and cost-penalized convex optimization:

```math
\max_{w} \left( w^T \hat{\alpha}_t - \frac{\lambda}{2} w^T \Sigma_t w - \sum_{i=1}^N C_{i, t} |\Delta w_i| - \kappa \|\Delta w\|_1 \right)
```

subject to dollar neutrality ($\sum w_i = 0$), leverage bounds ($\|w\|_1 \le L_{\text{max}}$), position limits, and factor neutrality.

---

## 4. Empirical Safeguards (Quant Traps)

1. **Survivorship Bias:** Primary MVP targets liquid ETF universes (SPY, QQQ, IWM, sector ETFs) with continuous histories. When evaluating individual equities, point-in-time constituent histories including delisted assets are required.
2. **Purged & Embargoed Cross-Validation:** Labels with $H$-day horizons must purge overlapping samples and apply a 5–10 day embargo buffer to prevent temporal leakage.
3. **Net-of-Cost Evaluation:** All reported Sharpe ratios and returns incorporate realistic fee schedules (5–25 bps) and turnover penalties.
