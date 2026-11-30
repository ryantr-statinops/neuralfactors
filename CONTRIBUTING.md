# Contributing to NeuralFactor

Thank you for contributing to NeuralFactor. This guide outlines development setup and contribution guidelines.

---

## 1. Development Setup

### Fast Setup with `uv` (Recommended)

```bash
# 1. Clone repository
git clone https://github.com/ryantr-statinops/neuralfactors.git
cd neuralfactors

# 2. Sync virtual environment and dependencies
uv sync --extra dev
source .venv/bin/activate

# 3. (Optional) Install pre-commit hooks
uv run pre-commit install
```

### Containerized Setup with Docker

```bash
# Start an interactive container session
docker compose run --rm dev

# Or run automated tests directly
docker compose run --rm test
```

### Standard Pip Fallback

```bash
python3 -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

---

## 2. Quantitative Discipline & Rules

All contributions touching data, factors, models, or backtests must satisfy these non-negotiable principles:
1. **Point-in-Time Causality:** Features ($X_{i, t}$) and macro context ($Z_t$) must be calculated strictly using backward-looking windows $[t-W, t]$.
2. **Cross-Sectional Standardization:** Scaling and ranking must only normalize across assets present at timestamp $t$. No full-sample standardizations.
3. **Purged Walk-Forward Splits:** Models must be validated using purged and embargoed time-series splits (`gap >= horizon + embargo`).
4. **Net-of-Cost Reporting:** Strategy evaluations must account for trading frictions (fees, slippage, and turnover penalties).

---

## 3. Code Style & Testing

Before submitting a Pull Request, format and test your changes:

```bash
# Format code
uv run black .

# Lint code
uv run ruff check . --fix

# Run test suite
uv run pytest
```

---

## 4. Git Commit Conventions

We follow [Conventional Commits](https://www.conventionalcommits.org/):
- `feat:` New features or modules.
- `fix:` Bug fixes.
- `docs:` Documentation updates.
- `test:` Adding or updating tests.
- `refactor:` Code refactoring without behavior change.
- `build:` Build system, dependencies, or CI updates.
