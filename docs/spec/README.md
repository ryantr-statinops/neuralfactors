# Specification Overview & Reading Guide

This document connects the individual technical specifications for NeuralFactor and outlines the recommended reading sequence.

---

## Recommended Reading Order

Read the specifications in this order to follow the data and computation flow from raw features to live portfolio evaluation:

1. **[01. Factor Interaction Discovery](01_interaction_discovery.md)**
   * Why linear factor additions fail.
   * How explicit bilinear cross layers (DCN-v2) and attribution discover non-linear combinations.
2. **[02. Conditional Intelligence](02_conditional_intelligence.md)**
   * Why alpha decays or inverts across different regimes.
   * How FiLM (Feature-wise Linear Modulation) gates factor weights based on macro/volatility context ($Z_t$).
3. **[03. Cross-Sectional Ranking](03_cross_sectional_ranking.md)**
   * Why MSE regression distorts quant alpha models.
   * How differentiable Spearman rank correlation and ListNet rank losses produce standardized scores.
4. **[04. Portfolio Engine](04_portfolio_engine.md)**
   * How raw scores translate into executable target weights.
   * Constrained Markowitz optimization, quantile long-short spreads, and turnover friction penalties.
5. **[05. Quant Traps & Validation](05_quant_traps_and_validation.md)**
   * Critical defenses against lookahead bias and leakage.
   * Point-in-time cross-sectional scaling, purged/embargoed walk-forward splits, and post-cost reporting.
6. **[06. Architecture & Roadmap](06_architecture_and_roadmap.md)**
   * PyTorch model wiring diagram connecting FiLM, Cross Layers, and Ranking heads.
   * Repository structure and week-by-week implementation milestones.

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

## Detailed Index by Topic

| Topic | Primary Spec File | Key Concept / Formula |
|---|---|---|
| Bilinear Crosses | [01_interaction_discovery.md](01_interaction_discovery.md) | $x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l$ |
| Regime Conditioning | [02_conditional_intelligence.md](02_conditional_intelligence.md) | $\tilde{X}_{i, t} = \gamma(Z_t) \odot X_{i, t} + \beta(Z_t)$ |
| Ranking Loss | [03_cross_sectional_ranking.md](03_cross_sectional_ranking.md) | $\mathcal{L}_{\text{IC}} = - \rho_{\text{Pearson/Spearman}}(\hat{y}, y)$ |
| Turnover Penalty | [04_portfolio_engine.md](04_portfolio_engine.md) | $\max_w (w^T \hat{\alpha} - \frac{\lambda}{2} w^T \Sigma w - \kappa \|w - w_{\text{prev}}\|_1)$ |
| Leakage Prevention | [05_quant_traps_and_validation.md](05_quant_traps_and_validation.md) | Purged & Embargoed Walk-Forward Splits |
| Codebase Layout | [06_architecture_and_roadmap.md](06_architecture_and_roadmap.md) | `src/neuralfactor/` folder organization & 6-week plan |
