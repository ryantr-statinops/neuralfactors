# NeuralFactor

Research engine exploring non-linear financial factor interactions and regime-conditional alpha models using PyTorch.

![Status](https://img.shields.io/badge/status-design%20%26%20spec-orange)
![Python](https://img.shields.io/badge/python->=3.10-blue)
![License](https://img.shields.io/badge/license-Apache--2.0-green)

---

## What is NeuralFactor?

Most classical quantitative factor models assume linear and additive relationships:

```math
r_{i, t+1} = \alpha_i + \sum_{k=1}^K \beta_{i,k} \cdot f_{k,t} + \epsilon_{i, t+1}
```

NeuralFactor treats factor modeling as a non-linear surface learning problem where factors interact conditionally depending on macro context:

```math
\hat{r}_{i, t+1} = f_\theta(X_{i, t}, Z_t)
```

- $X_{i, t}$: Asset-level factor vector (momentum, volatility, liquidity, valuation).
- $Z_t$: Point-in-time macro and regime context vector (volatility regime, yield curve, liquidity stress).

---

## System Architecture Pipeline

![NeuralFactor System Architecture](docs/assets/system_pipeline.drawio.svg)

---

## Documentation & Reading Order

- **[High-Level Proposal & Concept Paper](docs/README.md):** The core thesis, motivations, and background.
- **[Specification Overview & Reading Guide](docs/spec/README.md):** Complete architectural index and recommended reading order across decoupled modules:
  - [01. Factor Interaction Discovery](docs/spec/01_interaction_discovery.md)
  - [02. Conditional Factor Intelligence](docs/spec/02_conditional_intelligence.md)
  - [03. Cross-Sectional Ranking](docs/spec/03_cross_sectional_ranking.md)
  - [04. Portfolio Engine](docs/spec/04_portfolio_engine.md)
  - [05. Quant Traps & Validation](docs/spec/05_quant_traps_and_validation.md)
  - [06. Architecture & Implementation Roadmap](docs/spec/06_architecture_and_roadmap.md)

---

## Core Methodology

1. **Bilinear Interaction Discovery:** Uses explicit cross layers to map factor pairs that produce synergistic alpha out-of-sample.
2. **Context Modulation (FiLM):** Dynamically scales and shifts factor sensitivities according to point-in-time macro regimes without blowing up parameter counts.
3. **Cross-Sectional Rank Objectives:** Directly optimizes differentiable rank correlation (Spearman / ListNet) rather than absolute return MSE.
4. **Friction-Aware Execution:** Enforces turnover penalties, realistic transaction fees (5–15 bps), dollar-neutrality, and position bounds.

---

## Project Status & Setup

The project is currently in **Phase 0: Design & Specification**.

### Installation (Development Mode)

```bash
# Clone the repository
git clone https://github.com/ryantr-statinops/neuralfactors.git
cd neuralfactors

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install package in editable mode with development dependencies
pip install -e ".[dev]"
```

---

## License

This project is licensed under the Apache-2.0 License. See [LICENSE](LICENSE) for details.
