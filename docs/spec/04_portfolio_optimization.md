# Module 04: Portfolio Optimization

## Objective
Convert cross-sectional model alpha scores into executable portfolio target weights while explicitly penalizing transaction costs, turnover churn, and variance.

## Problem Statement
High raw alpha signals frequently decay to negative net returns after deducting market frictions (bid-ask spread, broker commissions, borrow costs, and price impact). Unconstrained ranking allocation yields excessive turnover at every rebalancing date.

## Inputs & Outputs
- **Expected Alpha Vector:** $\hat{\alpha}_t \in \mathbb{R}^N$ from Module 03.
- **Asset Covariance Matrix:** $\Sigma_t \in \mathbb{R}^{N \times N}$ (estimated via rolling Ledoit-Wolf shrinkage).
- **Transaction Cost Vector:** $C_t \in \mathbb{R}^N$ ($C_{i, t} = \text{brokerage\_fee} + \frac{1}{2} \text{spread}_{i, t}$).
- **Previous Portfolio Weights:** $w_{\text{prev}} \in \mathbb{R}^N$.
- **Sector / Risk Exposure Matrix:** $B_t \in \mathbb{R}^{N \times K_{\text{risk}}}$.
- **Output:** Optimal target portfolio weights $w^*_t \in \mathbb{R}^N$.

---

## Quadratic Programming (QP) Formulation

At each rebalancing timestamp $t$, NeuralFactor solves the convex optimization problem:

```math
\max_{w} \left( w^T \hat{\alpha}_t - \frac{\lambda}{2} w^T \Sigma_t w - \sum_{i=1}^N C_{i, t} |\Delta w_i| - \kappa \|\Delta w\|_1 \right)
```

where:
- $\Delta w = w - w_{\text{prev}}$ is the trade vector.
- $\lambda > 0$ is the risk aversion parameter controlling volatility penalization.
- $C_{i, t} |\Delta w_i|$ directly subtracts linear trading costs for asset $i$.
- $\kappa \ge 0$ is a global turnover penalty suppressing minor non-productive rebalances.

### Portfolio Constraints

The optimization is subject to explicit linear and box constraints:

1. **Leverage & Neutrality Constraints:**
   - **Long/Short Dollar-Neutral:**
   
```math
\sum_{i=1}^N w_i = 0, \quad \sum_{i=1}^N |w_i| \le L_{\text{max}}
```

   - **Long-Only Fully Invested:**
   
```math
\sum_{i=1}^N w_i = 1.0, \quad w_i \ge 0 \quad \forall i
```

2. **Position Limits:**
   
```math
w_{\text{min}} \le w_i \le w_{\text{max}} \quad \forall i
```

   *(e.g., $-0.05 \le w_i \le 0.05$)*

3. **Sector & Factor Neutrality:**
   
```math
B_t^T w = 0
```

   *(ensures zero net exposure to sector dummies and benchmark beta)*

---

## Performance Tearsheet Metrics
Backtests evaluate realized post-cost returns:
- **Net Sharpe Ratio:** Annualized return divided by annualized volatility, calculated after subtracting all friction costs.
- **Turnover Rate:** Monthly two-sided portfolio churn: $\frac{1}{2} \sum_{i=1}^N |\Delta w_{i, t}|$.
- **Breakeven Transaction Cost:** Maximum fee tier (in basis points) at which strategy Sharpe ratio remains positive.

---

## Architectural Diagram

![Portfolio Engine & Turnover Optimizer](../assets/portfolio_engine.drawio.svg)
