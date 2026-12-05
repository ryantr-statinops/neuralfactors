# AGENTS.md

## Project Overview
NeuralFactor is a PyTorch research engine for exploring **non-linear financial factor interactions** and building **regime-conditional alpha models**. Instead of assuming linear/additive relationships like Fama-French, the project learns the function $\hat{r}_{i,t+1} = f_\theta(X_{i,t}, Z_t)$, where $X$ is an asset-level factor vector and $Z$ is the point-in-time macro/regime context. The scope covers four modules: interaction discovery (DCN), context modulation (FiLM), cross-sectional ranking (IC/rank losses), and a friction-aware portfolio engine.

> Current status: **PoC & Application Implemented (Synthetic-Verified); Empirical M4.4 Real-Data Gate Open**. Both Layer 1 (`src/poc/`) and Layer 2 (`src/application/`) are implemented and verified on synthetic data (`pytest`). Real-market ablation and net-of-cost Go/No-Go validation remain open in [docs/plan/milestones/m4_portfolio_and_ablation.md](docs/plan/milestones/m4_portfolio_and_ablation.md).

## Tech Stack & Environment
- **Language & Runtime:** Python `>=3.10` (declared in `pyproject.toml`)
- **Core Frameworks:** PyTorch `>=2.0`, NumPy, pandas, SciPy, PyArrow, PyYAML
- **Package & Environment Manager:** `uv` (recommended) with deterministic `uv.lock`, plus standard `pip` + `venv` compatibility
- **Containerization:** Docker (`Dockerfile`, `docker-compose.yml`)
- **Build backend:** `setuptools>=61.0` + `wheel`, with package discovery under `src/`
- **Dev & optional tooling:** `dev` (pytest, black, ruff, matplotlib, jupyter), `api` (fastapi, uvicorn, pydantic), `tracking` (mlflow)
- **CI:** GitHub Actions runs `ruff`, `black`, and `pytest` across Python 3.10-3.12 using `astral-sh/setup-uv`
- **Hooks:** `pre-commit` (trailing whitespace, YAML check, ruff, black)

## Build and Development Commands
- **Environment setup (uv - Recommended):**
  ```bash
  uv sync --extra dev --extra api
  source .venv/bin/activate
  ```
- **Environment setup (Docker):**
  ```bash
  docker compose run --rm dev
  ```
- **Environment setup (Traditional pip):**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  pip install -e ".[dev,api]"
  ```
- **CLI & SDK:** `neuralfactor` CLI (`application.cli.main:main`), `application.sdk.AlphaEngine`, `application.api.app`, and `examples/sdk_quickstart.py`

## Testing Commands
- **Run Tests (uv):** `uv run pytest`
- **Run Tests (Docker):** `docker compose run --rm test`
- **Format:** `uv run black .`
- **Lint:** `uv run ruff check .`

## Coding Style & Conventions (Inferred)
- **Layout:** two-layer `src/` layout — Layer 1 `src/poc/` (`data/`, `factors/`, `models/`, `evaluation/`, `backtest/`, `artifacts/`, `viz/`, `tracking/`) for research & PoC, and Layer 2 `src/application/` (`sdk/`, `cli/`, `api/`) for serving. `src/poc/` must never import `src/application/` (enforced by `tests/integration/test_architecture_boundaries.py`).
- **Naming:** `snake_case` for modules/files (`interaction_discovery.py`, `portfolio.py`); `PascalCase` for classes; `snake_case` for functions and variables.
- **PyTorch:** each layer/model is its own `nn.Module` (`dcn.py`, `film.py`, `net.py`); losses are kept separate in `losses.py`.
- **Configuration:** hyperparameters and universes are loaded from YAML files in `configs/` (`dataset.yaml`, `factors.yaml`, `model.yaml`, `backtest.yaml`), not hard-coded.
- **Tooling:** `ruff` (line length 100, rules E/W/F/I/UP/B) and `black` (line length 100); tests are pytest with `quick` / `slow` markers registered in `pyproject.toml`.
- **Tensors:** document tensor shapes in comments (e.g. `# [N, K]`, `# [B, N, K]`).
- **Mandatory quantitative principles:**
  - Every feature/regime must be **causal** (only use the $[t-W, t]$ window); never use full-sample data to normalize or cluster.
  - Cross-sectional normalization must only use assets present at time $t$.
  - Validation must use **purged + embargoed walk-forward** (gap $\ge H + \text{embargo}$); no K-fold or random shuffling.
  - All performance metrics must be **net-of-cost**, reported with turnover and breakeven cost.
- **Math:** formulas in documentation use ```math``` code blocks (not `$$`).
- **Data & artifacts:** `data/`, `*.parquet`, `*.csv`, `*.pth`, `checkpoints/`, and `experiments/` are gitignored — do not commit them.

## Restrictions & Rules
- Do not add new libraries (dependencies) unless explicitly requested.
- Always re-run the Testing command after modifying source code.
- Do not commit raw/processed data, model checkpoints, or experiment outputs.
- Do not create features, labels, or normalization steps that could look ahead or leak information; every pipeline change must preserve point-in-time correctness.
- Do not claim "white-box" behavior or superior performance without out-of-sample ablation results after transaction costs.
- Follow `CONTRIBUTING.md` (Conventional Commits) and `.agents/rules/quant_discipline.md` for repository-wide rules.
