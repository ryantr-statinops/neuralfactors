# Module 04: Portfolio Engine

## Goal
Translate raw cross-sectional model scores into executable portfolio target weights while controlling risk, turnover, and market frictions.

## The Problem
Many quantitative strategies exhibit appealing gross return profiles that rapidly vanish once realistic transaction fees, borrow costs, and bid-ask slippage are applied.

## Inputs
- Expected alpha score vector: $X_{\alpha} \in \mathbb{R}^N$ from Module 03.
- Asset covariance matrix: $\Sigma_t \in \mathbb{R}^{N \times N}$ (estimated via rolling shrinkage, Ledoit-Wolf, or multi-factor risk models).
- Transaction cost vector: $C_t \in \mathbb{R}^N$ representing proportional bid-ask spread and estimated market impact ($C_{i, t} \approx \text{fee} + \frac{1}{2}\text{spread}_i$).
- Current portfolio weights: $w_{\text{prev}} \in \mathbb{R}^N$.
- Sector / risk factor exposure matrix: $B_t \in \mathbb{R}^{N \times K_{\text{risk}}}$.

## Optimization Problem Formulation

NeuralFactor solves a turnover- and cost-penalized convex optimization program at each rebalance date $t$:

```math
\max_{w} \left( w^T \hat{\alpha}_t - \frac{\lambda}{2} w^T \Sigma_t w - \sum_{i=1}^N C_{i, t} |\Delta w_i| - \kappa \|\Delta w\|_1 \right)
```

where:
- $\Delta w = w - w_{\text{prev}}$ is the trade rebalance vector.
- $\lambda > 0$ is the risk aversion parameter penalizing portfolio variance.
- $C_{i, t} |\Delta w_i|$ directly penalizes proportional execution costs for asset $i$.
- $\kappa \ge 0$ is a global turnover penalty curbing portfolio churn.

### Explicit Portfolio Constraints

The optimization is subject to realistic execution and mandate bounds:

1. **Dollar Neutrality / Leverage Bound:**
   - Long/Short dollar-neutral mandate:

```math
\sum_{i=1}^N w_i = 0, \quad \|w\|_1 = \sum_{i=1}^N |w_i| \le L_{\text{max}}
```

   - Long-Only fully-invested mandate:

```math
\sum_{i=1}^N w_i = 1.0, \quad w_i \ge 0 \quad \forall i
```

2. **Individual Position Limits:**

```math
w_{\text{min}} \le w_i \le w_{\text{max}}
```

   *(e.g. $-0.05 \le w_i \le 0.05$ for a 50-stock long/short book)*

3. **Sector & Factor Neutrality Constraints:**

```math
B_t^T w = 0
```

   *(zero net exposure to sector dummies and market beta)*

## Benchmark Strategies
- **Quantile Top-Bottom Spread:** Simple heuristic allocating equal weight to Top 20% (long) and Bottom 20% (short).
- **Turnover-Constrained Markowitz:** Convex optimization solved via quadratic programming (`cvxpy` / `scipy.optimize`).

## Outputs
- Target portfolio weight vector $w_t$.
- Post-cost backtest tearsheet: Annualized Return, Sharpe Ratio, Sortino Ratio, Maximum Drawdown, Value at Risk (VaR).
- Realized monthly turnover rate and capacity analysis across different friction tiers (5 bps, 10 bps, 25 bps).

---

## Architectural Visualization

![Portfolio Engine & Turnover Optimizer](../assets/portfolio_engine.drawio.svg)
