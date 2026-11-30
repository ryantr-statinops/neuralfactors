# NeuralFactor

Research engine exploring non-linear factor interactions and regime-conditional alpha models.

## Modular Specifications

The full specification is organized into decoupled modules under `docs/spec/`:

- [docs/spec/README.md](docs/spec/README.md) - System overview & index
- [01. Factor Interaction Discovery](docs/spec/01_interaction_discovery.md)
- [02. Conditional Intelligence](docs/spec/02_conditional_intelligence.md)
- [03. Cross-Sectional Ranking](docs/spec/03_cross_sectional_ranking.md)
- [04. Portfolio Engine](docs/spec/04_portfolio_engine.md)
- [05. Quant Traps & Validation](docs/spec/05_quant_traps_and_validation.md)
- [06. Architecture & Roadmap](docs/spec/06_architecture_and_roadmap.md)

*(Consolidated document is also available at [docs/neuralfactor_proposal.md](docs/neuralfactor_proposal.md))*

## Overview

Most traditional factor models assume factors combine linearly. NeuralFactor investigates two practical gaps:
- Non-linear interactions between factors (e.g. momentum behaving differently under liquidity extremes).
- Macro / regime conditioning via feature modulation (FiLM).

## Core Setup

- **Discovery:** Explicit cross layers to map factor-to-factor interactions.
- **Conditioning:** Context gating to scale factor sensitivity by regime.
- **Ranking:** Cross-sectional rank loss targeting Information Coefficient (IC) directly.
- **Portfolio:** Realistic vectorized backtesting with purged labels and turnover penalties.
