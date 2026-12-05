# NeuralFactor

PyTorch framework exploring non-linear factor interactions and regime conditioning for cross-sectional quantitative strategies.

![Status](https://img.shields.io/badge/status-PoC%20%26%20App%20Implemented-brightgreen)
![Python](https://img.shields.io/badge/python->=3.10-blue)
![uv](https://img.shields.io/badge/package%20manager-uv-blueviolet)
![Docker](https://img.shields.io/badge/docker-ready-blue)
![License](https://img.shields.io/badge/license-Apache--2.0-green)

---

## What is NeuralFactor?

Standard quantitative factor models assume linear and additive relationships:

```math
r_{i, t+1} = \alpha_i + \sum_{k=1}^K \beta_{i,k} \cdot f_{k,t} + \epsilon_{i, t+1}
```

NeuralFactor addresses two practical limitations of this assumption:
1. **Factor Interactions:** High momentum with low volatility performs very differently from high momentum with high volatility.
2. **Regime Conditioning:** Factor alpha depends on market conditions (e.g. liquidity, volatility, yield curve).

The framework models the non-linear interaction surface conditional on point-in-time macro context:

```math
\hat{r}_{i, t+1} = f_\theta(X_{i, t}, Z_t)
```

- $X_{i, t}$: Standardized factor vector for asset $i$ at timestamp $t$.
- $Z_t$: Point-in-time macro context vector at timestamp $t$.

---

## System Pipeline

![NeuralFactor System Architecture](docs/assets/system_pipeline.drawio.svg)

---

## Documentation & Reading Order

- **[Research Proposal](docs/README.md):** Problem statement, core thesis, and design choices.
- **[Technical Specifications](docs/spec/README.md):** Complete architectural specifications across modular components:
  - [01. Factor Interactions](docs/spec/01_factor_interactions.md)
  - [02. Regime Conditioning](docs/spec/02_regime_conditioning.md)
  - [03. Cross-Sectional Ranking](docs/spec/03_cross_sectional_ranking.md)
  - [04. Portfolio Optimization](docs/spec/04_portfolio_optimization.md)
  - [05. Validation & Leakage Safeguards](docs/spec/05_validation_and_leakage.md)
  - [06. Architecture & Implementation Roadmap](docs/spec/06_architecture_and_roadmap.md)
- **[Developer Guide](docs/dev/README.md):** Package DAG, data/tensor/config contracts, and operational runbooks.
- **[Execution Plan](docs/plan/README.md):** 6-week roadmap, milestone Go/No-Go gates, ADRs, and experiment templates.

---

## Core Components

1. **Factor Interactions:** Uses explicit bilinear cross layers (DCN-v2) to compute degree-2 and degree-3 factor combinations without manual feature engineering.
2. **Regime Conditioning:** Uses Feature-wise Linear Modulation (FiLM) to dynamically scale and shift factor sensitivities based on causal macro variables ($Z_t$).
3. **Cross-Sectional Ranking:** Optimizes differentiable rank correlation losses (Pearson IC / Soft-Rank Spearman) rather than point MSE regression.
4. **Portfolio Optimization:** Markowitz quadratic program penalized by transaction costs ($C_t$) and turnover ($\kappa$), with leverage and dollar-neutrality constraints.

---

## Project Status & Setup

The codebase implements both **Layer 1 (`src/poc/`)** — Research & PoC Core (`data`, `factors`, `models`, `evaluation`, `backtest`, `artifacts`, `viz`, `tracking`) — and **Layer 2 (`src/application/`)** — Serving Layer (`sdk`, `cli`, `api`), verified on synthetic data. Empirical real-market ablation and net-of-cost Go/No-Go validation remain open in [M4](docs/plan/milestones/m4_portfolio_and_ablation.md).

### Fast Setup with `uv` (Recommended)

```bash
# Clone the repository
git clone https://github.com/ryantr-statinops/neuralfactors.git
cd neuralfactors

# Create virtual environment and sync all dependencies (including API serving extra)
uv sync --extra dev --extra api
source .venv/bin/activate

# Run tests and SDK quickstart
uv run pytest
uv run python examples/sdk_quickstart.py
```

### Containerized Setup with Docker

```bash
# Start interactive development shell
docker compose run --rm dev

# Or run tests directly in container
docker compose run --rm test
```

### Standard Pip Fallback

```bash
python3 -m venv venv
source venv/bin/activate
pip install -e ".[dev,api]"
pytest
```

---

## License

This project is licensed under the Apache-2.0 License. See [LICENSE](LICENSE) for details.
