# ADR-0003: Dependency Governance & Minimal Runtime Footprint

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

Research repositories frequently accumulate unpinned or redundant libraries (multiple data downloaders, heavy optimization wrappers, plotting stacks), slowing Docker/CI builds and complicating `uv.lock` reproducibility.

## Decision

Do not add new dependencies to `pyproject.toml` unless explicitly requested and justified. Current core dependencies (`torch`, `numpy`, `pandas`, `scipy`, `pyarrow`, `pyyaml`) must be preferred—for instance, using `scipy.optimize` or projected gradient methods for QP before considering external solvers like `cvxpy`.

## Consequences

- **Positive:** Deterministic `uv.lock`, faster CI (`astral-sh/setup-uv@v5`), and lean Docker images.
- **Negative:** Data ingestion (`loader.py`) and QP (`portfolio.py`) in M1/M4 must either use standard HTTP/stdlib/SciPy primitives or explicitly propose a dependency ADR when external packages are needed.
