# Specification Overview & Reading Guide

This document maps out the technical specifications for NeuralFactor and outlines the recommended reading sequence.

---

## Module Cross-Reference Mapping

To connect high-level conceptual modules (used in the core proposal) with the detailed technical specifications:

| Concept Module (`docs/README.md`) | Spec Document (`docs/spec/`) | Scope & Core Responsibility |
|---|---|---|
| **Module A: Factor Interaction Discovery** | [01_interaction_discovery.md](01_interaction_discovery.md) | Explicit bilinear feature crosses, second-order gradient attribution |
| **Module B: Conditional Factor Intelligence** | [02_conditional_intelligence.md](02_conditional_intelligence.md) | FiLM context gating, point-in-time regime feature formulation |
| **Module C: Neural Cross-Sectional Ranking** | [03_cross_sectional_ranking.md](03_cross_sectional_ranking.md) | Differentiable rank objectives (Pearson / Soft-Rank Spearman) |
| **Module D: Neural Factor Portfolio Engine** | [04_portfolio_engine.md](04_portfolio_engine.md) | Cost-penalized Markowitz optimization, turnover control, constraints |
| *Cross-Cutting: Quant Traps & Validation* | [05_quant_traps_and_validation.md](05_quant_traps_and_validation.md) | Purged walk-forward split, survivorship bias defense, leakage guard |
| *Cross-Cutting: System Architecture* | [06_architecture_and_roadmap.md](06_architecture_and_roadmap.md) | PyTorch model wiring, codebase layout, and 6-week milestones |

---

## Recommended Reading Order

Read the specifications in this sequence to follow the data and computation flow:

1. **[01. Factor Interaction Discovery](01_interaction_discovery.md)**
   * Why linear factor additions fail to capture synergistic edge.
   * Explicit bilinear cross layers ($x_0 \odot (W_l x_l + b_l)$) and attribution heatmaps.
2. **[02. Conditional Intelligence](02_conditional_intelligence.md)**
   * Why alpha decays or inverts across market regimes.
   * How FiLM gates modulate factor weights based strictly on point-in-time context ($Z_t$).
3. **[03. Cross-Sectional Ranking](03_cross_sectional_ranking.md)**
   * Why MSE regression distorts ranking across cross-sectional universes.
   * Differentiable ranking loss functions optimizing Information Coefficient (IC) directly.
4. **[04. Portfolio Engine](04_portfolio_engine.md)**
   * Turning raw rank scores into execution-ready target weights.
   * Optimization with transaction cost penalties ($C_t$), turnover penalties, and neutrality constraints.
5. **[05. Quant Traps & Validation](05_quant_traps_and_validation.md)**
   * Critical defenses: lookahead leakage, overlapping forward labels (Purging & Embargoing), and survivorship bias.
6. **[06. Architecture & Implementation Roadmap](06_architecture_and_roadmap.md)**
   * Complete PyTorch architecture diagram connecting FiLM, Cross Layers, and Ranking heads.
   * Phased implementation milestones from data engine to ablation studies.

---

## System Topology & Data Flow

```mermaid
flowchart TD
    subgraph Data Layer
        A["Asset Factor Vector (X_it)"] --> Prep
        B["Macro & Regime Vector (Z_t)"] --> Prep
        Prep["Point-in-Time Purged Scaler"]
    end

    subgraph Core Neural Modules
        Prep --> M1["01: Interaction Discovery (DCN)"]
        Prep --> M2["02: Conditional Intelligence (FiLM)"]
        M1 & M2 --> M3["03: Cross-Sectional Ranking (IC Loss)"]
    end

    subgraph Portfolio & Execution
        M3 --> M4["04: Portfolio Engine (Markowitz + Turnover Cost)"]
        M4 --> Backtest["Vectorized Backtest with Frictions"]
    end
```

---

## Key Mathematical Formulations

| Mechanism | Primary Spec File | Exact Mathematical Formulation |
|---|---|---|
| Explicit Crosses | [01_interaction_discovery.md](01_interaction_discovery.md) | `$x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l$` |
| FiLM Modulation | [02_conditional_intelligence.md](02_conditional_intelligence.md) | `$\tilde{X}_{i, t} = \gamma(Z_t) \odot X_{i, t} + \beta(Z_t)$` |
| Rank Loss (Correlation) | [03_cross_sectional_ranking.md](03_cross_sectional_ranking.md) | `$\mathcal{L}_{\text{IC}} = - \rho(\hat{y}, y)$` |
| Cost-Penalized Markowitz | [04_portfolio_engine.md](04_portfolio_engine.md) | `$\max_w (w^T \hat{\alpha} - \frac{\lambda}{2} w^T \Sigma w - \Delta w^T C_t - \kappa \|w - w_{\text{prev}}\|_1)$` |
| Purged Split Gap | [05_quant_traps_and_validation.md](05_quant_traps_and_validation.md) | `$\text{Gap} \ge H + \text{Embargo}$` |
