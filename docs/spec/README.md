# Technical Specifications & Overview

This document outlines the technical specifications for NeuralFactor and the recommended reading order.

---

## Module Mapping

Mapping between conceptual modules and technical specification documents:

| Module | Spec Document | Primary Responsibility |
|---|---|---|
| **Module 01: Factor Interactions** | [01_factor_interactions.md](01_factor_interactions.md) | Bilinear feature crosses, 2nd-order interaction attribution |
| **Module 02: Regime Conditioning** | [02_regime_conditioning.md](02_regime_conditioning.md) | FiLM context gating, point-in-time causal macro features |
| **Module 03: Cross-Sectional Ranking** | [03_cross_sectional_ranking.md](03_cross_sectional_ranking.md) | Differentiable rank objectives (Pearson / Soft-Rank Spearman) |
| **Module 04: Portfolio Optimization** | [04_portfolio_optimization.md](04_portfolio_optimization.md) | Markowitz QP with turnover penalty, cost vector, and constraints |
| **Validation & Safeguards** | [05_validation_and_leakage.md](05_validation_and_leakage.md) | Purged walk-forward split, survivorship bias defense, leakage guard |
| **System Architecture** | [06_architecture_and_roadmap.md](06_architecture_and_roadmap.md) | PyTorch model topology, codebase layout, and 6-week milestones |

---

## Recommended Reading Order

Read the specifications in this sequence to follow the data and computation flow:

1. **[01. Factor Interactions](01_factor_interactions.md)**
   * Why linear factor models fail to capture non-linear factor pairs.
   * Explicit bilinear cross layers ($x_0 \odot (W_l x_l + b_l)$) and 2nd-order attribution.
2. **[02. Regime Conditioning](02_regime_conditioning.md)**
   * Why factor performance shifts across macro regimes.
   * FiLM gating conditioning factor weights on causal context ($Z_t$).
3. **[03. Cross-Sectional Ranking](03_cross_sectional_ranking.md)**
   * Why MSE regression distorts relative asset selection.
   * Differentiable ranking loss functions optimizing rank correlation directly.
4. **[04. Portfolio Optimization](04_portfolio_optimization.md)**
   * Converting alpha scores into executable portfolio target weights.
   * Convex quadratic programming with transaction cost penalties ($C_t$) and turnover limits.
5. **[05. Validation & Leakage Safeguards](05_validation_and_leakage.md)**
   * Practical safeguards: lookahead leakage, overlapping forward labels (Purging & Embargoing), and survivorship bias.
6. **[06. Architecture & Implementation Roadmap](06_architecture_and_roadmap.md)**
   * PyTorch architecture connecting FiLM, Cross Layers, and Ranking head.
   * Phased 6-week implementation plan.

---

## System Pipeline & Data Flow

![NeuralFactor System Pipeline](../assets/system_pipeline.drawio.svg)

---

## Key Mathematical Formulations

| Component | Spec File | Mathematical Formulation |
|---|---|---|
| Explicit Crosses | [01_factor_interactions.md](01_factor_interactions.md) | `$x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l$` |
| FiLM Modulation | [02_regime_conditioning.md](02_regime_conditioning.md) | `$\tilde{X}_{i, t} = \gamma(Z_t) \odot X_{i, t} + \beta(Z_t)$` |
| Rank Loss (Correlation) | [03_cross_sectional_ranking.md](03_cross_sectional_ranking.md) | `$\mathcal{L}_{\text{IC}} = - \rho(\hat{y}, y)$` |
| Cost-Penalized Markowitz | [04_portfolio_optimization.md](04_portfolio_optimization.md) | `$\max_w (w^T \hat{\alpha} - \frac{\lambda}{2} w^T \Sigma w - \Delta w^T C_t - \kappa \|w - w_{\text{prev}}\|_1)$` |
| Purged Split Gap | [05_validation_and_leakage.md](05_validation_and_leakage.md) | `$\text{Gap} \ge H + \text{Embargo}$` |
