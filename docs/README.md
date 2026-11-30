# NeuralFactor

Research engine exploring non-linear factor interactions and regime-conditional alpha models.

## Why this exists

Standard factor models (Fama-French, Carhart, linear cross-sectional regressions) assume factors act linearly and independently:

```math
r_{i, t+1} = \alpha_i + \sum_{k=1}^K \beta_{i,k} \cdot f_{k,t} + \epsilon_{i, t+1}
```

In real markets, this assumption fails in two obvious ways:
1. **Factor interactions are non-linear:** High momentum alone often means nothing or reverts. High momentum combined with low volatility and strong liquidity, however, behaves like a completely different signal.
2. **Context dictates factor effectiveness:** Value works in certain liquidity and macro setups, then dies for years. Momentum thrives in low-vol bull trends and blows up during violent reversals.

Instead of throwing a neural net at raw OHLCV to predict tomorrow's closing price (which is mostly noise), NeuralFactor focuses on learning the non-linear surface where factors interact conditioned on the macro regime:

```math
\hat{r}_{i, t+1} = f_\theta(X_{i, t}, Z_t)
```

where $X_{i, t}$ is the asset-level factor vector and $Z_t$ is the macro / market context vector.

---

## Core Modules

NeuralFactor is split into four decoupled components.

```mermaid
flowchart TD
    subgraph Data
        A["Asset Factor Vector (X_it)"] --> Prep
        B["Macro & Regime Vector (Z_t)"] --> Prep
        Prep["Point-in-Time Purged Scaler"]
    end

    subgraph Neural Core
        Prep --> M1["Module A: Interaction Discovery"]
        Prep --> M2["Module B: Conditional Intelligence"]
        M1 & M2 --> M3["Module C: Cross-Sectional Ranking"]
    end

    subgraph Portfolio
        M3 --> M4["Module D: Portfolio Engine"]
        M4 --> Backtest["Vectorized Backtest with Frictions"]
    end
```

### Module A: Factor Interaction Discovery
Finds which factor combinations actually hold predictive signal without guessing beforehand.

- **Input:** Cross-sectional factor matrix $X_t \in \mathbb{R}^{N \times K}$.
- **Mechanism:** Explicit bilinear crosses (inspired by DCN-v2) mixed with MLP layers. Gradients and path-based attributions measure the second-order cross effect:

```math
\text{Interaction}(f_a, f_b) = \mathbb{E} \left[ \left| \frac{\partial^2 \hat{r}}{\partial f_a \partial f_b} \right| \right]
```

- **Output:**
  - Factor-to-factor interaction heatmap.
  - Ranked list of high-conviction combinations.
  - Out-of-sample Information Coefficient (IC) per interaction pair.

### Module B: Conditional Factor Intelligence
Explores under what exact market conditions a factor or pair of factors performs or breaks down.

- **Input:** Asset factors $X_{i, t}$ and market regime vector $Z_t$ (e.g., yield slope, realized index volatility, market breadth, liquidity stress).
- **Mechanism:** Feature-wise Linear Modulation (FiLM) or context gating. The context network outputs per-feature scaling and shifting parameters:

```math
\gamma(Z_t), \beta(Z_t) = \text{MLP}_{\text{gate}}(Z_t)
```
```math
\tilde{X}_{i, t} = \gamma(Z_t) \odot X_{i, t} + \beta(Z_t)
```

- **Output:**
  - Factor sensitivity curves across macro variables.
  - Performance attribution broken down by regime (Bull / Bear / High Vol / Illiquid).
  - Dynamic factor weights over time.

### Module C: Cross-Sectional Ranking
Generates cross-sectional alpha scores for the target universe at every timestamp $t$.

- **Input:** Modulated features from Modules A & B across all assets in the universe.
- **Mechanism:** Neural ranker optimized directly against rank correlation instead of MSE:

```math
\mathcal{L}_{\text{Rank}} = 1 - \rho_{\text{Spearman}}(\hat{y}_t, y_t)
```

  or pairwise ranking loss / ListNet.
- **Output:**
  - Normalized cross-sectional alpha score ($z$-score or percentile $[0, 1]$).
  - Quantile / decile spread performance metrics.

### Module D: Portfolio Engine
Turns raw model rankings into tradeable weights while keeping risk and transaction costs in check.

- **Input:** Alpha scores, predicted covariance matrix $\Sigma_t$, and transaction cost estimates $C_t$.
- **Mechanism:** Quantile long-short spreads or constrained Markowitz optimization penalized by turnover:

```math
\max_{w} \left( w^T \hat{\alpha} - \frac{\lambda}{2} w^T \Sigma w - \kappa \|w - w_{\text{prev}}\|_1 \right)
```

- **Output:**
  - Target portfolio weights $w_t$.
  - Realistic post-cost PnL, annualized Sharpe, Max Drawdown, and monthly turnover rates.

---

## Model Architecture

The core model blends explicit feature crosses with context modulation:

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

Why this setup:
- Explicit cross layers avoid black-box opacity; you can inspect the learned weight matrices directly to see which factors pair up.
- FiLM layers allow macro variables to scale or shut down signals dynamically without blowing up parameter count.

---

## Quant Traps & Fixes

Most impressive quant ML results in papers are just bugs in the evaluation setup. NeuralFactor enforces strict rules:

### 1. Data Leakage (Point-in-Time)
- **Problem:** Normalizing features over the entire dataset or using rolling lookbacks that spill into future timestamps.
- **Rule:** Every transformation (z-score, ranking, scaling) is strictly computed cross-sectionally at timestamp $t$ or fitted strictly on rolling past windows $[t-W, t]$.

### 2. Overlapping Forward Labels
- **Problem:** Forecasting multi-day returns (e.g., 5-day return $r_{t \to t+5}$) causes samples at $t$ and $t+1$ to share future return data. Random splits or standard cross-validation cause catastrophic label leakage.
- **Rule:** Use strictly chronological Walk-Forward Validation with **Purging** and **Embargoing**:

```
Train Fold: [Day 1 ................. Day 100]
Purge Gap:                                  [101..105] (Dropped: labels cross into test)
Test Fold:                                            [106 ....... Day 130]
Embargo:                                                                   [131..135] (Dropped: correlation buffer)
Next Train Fold:                                                                       [136 ...]
```

### 3. Misaligned Loss Functions
- **Problem:** Standard MSE optimizes for return magnitude outliers. A single stock moving 20% on earnings distorts the gradients, ignoring the subtle cross-sectional ordering across the rest of the universe.
- **Rule:** Optimize differentiable Spearman rank correlation or ListNet rank loss:

```math
\mathcal{L}_{\text{IC}} = - \frac{\sum (\hat{y} - \bar{\hat{y}})(y - \bar{y})}{\sqrt{\sum (\hat{y} - \bar{\hat{y}})^2 \sum (y - \bar{y})^2}}
```

### 4. Turnover & Friction Illusion
- **Problem:** High daily rank churn creates high paper Sharpe that completely evaporates under 5 bps of fees and slippage.
- **Rule:** All evaluations report post-cost metrics using realistic fee schedules (5–10 bps for liquid US assets) and penalize excessive turnover.

---

## Codebase Layout

```text
neuralfactor/
├── configs/
│   ├── dataset.yaml            # Universe definitions, dates
│   ├── factors.yaml            # Factor formula list
│   ├── model.yaml              # Hyperparameters (DCN + FiLM)
│   └── backtest.yaml           # Fee model, rebalance cadence
├── data/                       # Local raw/processed data (gitignored)
├── notebooks/
│   ├── 01_eda_factors.ipynb
│   ├── 02_factor_interactions.ipynb
│   ├── 03_regime_analysis.ipynb
│   └── 04_backtest_tearsheet.ipynb
├── src/neuralfactor/
│   ├── data/
│   │   ├── loader.py           # Ingestion from providers
│   │   ├── splitter.py         # Purged & embargoed time-series split
│   │   └── dataset.py          # PyTorch cross-sectional dataset
│   ├── factors/
│   │   ├── technical.py        # Momentum, volatility, reversal
│   │   ├── liquidity.py        # Amihud, turnover, spread
│   │   └── context.py          # Macro / regime variables
│   ├── models/
│   │   ├── dcn.py              # Cross network layers
│   │   ├── film.py             # Context conditioning
│   │   ├── net.py              # Combined model
│   │   └── losses.py           # Differentiable rank / IC losses
│   ├── engine/
│   │   ├── discovery.py        # Interaction extraction
│   │   └── ranking.py          # Cross-sectional inference
│   └── backtest/
│       ├── portfolio.py        # Allocation & rebalancing logic
│       └── metrics.py          # IC, Sharpe, Drawdown, Turnover
├── tests/
├── train.py
├── evaluate.py
└── backtest.py
```

---

## Roadmap

- **Phase 1: Clean Data & Leakage-Free Pipeline**
  - Select liquid universe (large cap US equities or liquid sector ETFs).
  - Compute baseline factors: Momentum (1M/3M/12M), Realized Volatility, Amihud illiquidity, Drawdown.
  - Implement purged walk-forward splitter with point-in-time checks.
- **Phase 2: Baseline Models & Custom Losses**
  - Implement PyTorch cross-sectional dataset.
  - Establish Linear regression and plain MLP baselines.
  - Plug in differentiable Spearman IC loss.
- **Phase 3: FiLM Context Gating (Module B)**
  - Add macro context inputs (e.g. index trend, realized vol regime).
  - Implement FiLM layer to condition factor weights on context.
- **Phase 4: Interaction Discovery & Ranking (Modules A & C)**
  - Integrate explicit cross layers.
  - Extract second-order interaction weights and plot heatmaps.
  - Track out-of-sample IC progression.
- **Phase 5: Portfolio Engine & Friction Checks (Module D)**
  - Build vectorized quantile backtester.
  - Apply realistic slippage / fee tiers.
  - Measure decay under turnover penalties.
- **Phase 6: Ablation & Validation**
  - Run full ablation: Linear vs MLP vs DCN vs DCN+FiLM.
  - Document whether added complexity actually survives out-of-sample costs.
