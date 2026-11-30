# NeuralFactor

Research engine exploring non-linear factor interactions and regime-conditional alpha models.

## Documentation

- **Proposal & Full Overview:** [docs/README.md](docs/README.md)
- **Modular Specifications & Reading Order:** [docs/spec/README.md](docs/spec/README.md)

## Core Setup

- **Discovery:** Explicit cross layers (DCN-v2) to map factor-to-factor interactions.
- **Conditioning:** Context gating (FiLM) to scale factor sensitivity by macro/volatility regime.
- **Ranking:** Cross-sectional rank loss targeting Information Coefficient (IC) directly.
- **Portfolio:** Realistic vectorized backtesting with purged labels and turnover penalties.
