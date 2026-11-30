# NeuralFactor Specification Overview

Technical architecture and modular specifications for NeuralFactor.

## System Topology

```mermaid
flowchart TD
    subgraph Data Layer
        A["Asset Factor Vector (X_it)"] --> Prep
        B["Macro & Regime Vector (Z_t)"] --> Prep
        Prep["Point-in-Time Purged Scaler"]
    end

    subgraph Core Neural Modules
        Prep --> M1["01: Interaction Discovery"]
        Prep --> M2["02: Conditional Intelligence"]
        M1 & M2 --> M3["03: Cross-Sectional Ranking"]
    end

    subgraph Portfolio & Execution
        M3 --> M4["04: Portfolio Engine"]
        M4 --> Backtest["Vectorized Backtest with Frictions"]
    end
```

## Module Index

1. [01. Factor Interaction Discovery](01_interaction_discovery.md) - Non-linear factor crossing and interaction ranking.
2. [02. Conditional Intelligence](02_conditional_intelligence.md) - FiLM-based macro/regime context modulation.
3. [03. Cross-Sectional Ranking](03_cross_sectional_ranking.md) - Differentiable rank optimization and scoring.
4. [04. Portfolio Engine](04_portfolio_engine.md) - Quantile allocation, risk control, and execution costs.
5. [05. Quant Traps & Validation](05_quant_traps_and_validation.md) - Point-in-time rules, purging, embargoing, and leakage prevention.
6. [06. Architecture & Roadmap](06_architecture_and_roadmap.md) - Model wiring, repo structure, and 6-week milestones.
