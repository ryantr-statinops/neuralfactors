# Module 04: Portfolio Engine

## Goal
Transform model ranking signals into tradeable target weights while controlling risk, turnover, and market frictions.

## The Problem
Many ML trading strategies generate impressive gross returns that collapse once realistic transaction costs, slippage, and borrowing fees are factored in.

## Inputs
- Alpha scores $\hat{\alpha}_t$ from Module 03.
- Asset covariance matrix $\Sigma_t$ (rolling shrinkage estimator or factor risk model).
- Transaction cost estimates $C_t$ (spread + market impact).
- Current portfolio weights $w_{\text{prev}}$.

## Mechanism
- **Quantile Long-Short Benchmark:**
  Long top 20% (quintile 1), short bottom 20% (quintile 5), dollar-neutral.
- **Turnover-Penalized Markowitz Optimization:**

```math
\max_{w} \left( w^T \hat{\alpha}_t - \frac{\lambda}{2} w^T \Sigma_t w - \kappa \|w - w_{\text{prev}}\|_1 \right)
```

  where $\kappa$ penalizes trading turnover and $\lambda$ penalizes portfolio variance.
- **Cadence Control:**
  Weekly or bi-weekly rebalancing to curb unnecessary churning.

## Outputs
- Target portfolio weight vector $w_t$.
- Post-cost backtest equity curve and tearsheet.
- Key metrics: Annualized Return, Sharpe Ratio, Sortino Ratio, Max Drawdown, Monthly Turnover, and Capacity Estimates.
