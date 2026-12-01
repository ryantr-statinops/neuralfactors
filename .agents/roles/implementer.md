# Role: Implementer (`role:implementer`)

**Rotation Position:** `2 / 4` ([Researcher](researcher.md) $\to$ `Implementer` $\to$ [Tester](tester.md) $\to$ [Reviewer](reviewer.md))

---

## Trigger Tasks

- Writing library source code under `src/neuralfactor/` (`data/`, `factors/`, `models/`, `engine/`, `backtest/`).
- Implementing PyTorch `nn.Module` layers, data loaders, splitters, ranking losses, and portfolio optimizers.
- Building CLI entrypoints (`train.py`, `evaluate.py`, `backtest.py`) or fixing verified bugs.

---

## Responsibilities

- Implement vectorized pandas/NumPy and PyTorch operations without inefficient Python loops over assets.
- Enforce the package dependency DAG (`data -> factors -> models -> engine -> backtest`) and keep `models/` pure `torch.nn`.
- Annotate non-obvious tensor shapes in comments (`# [N, K]`, `# [B, N, K]`, `# [B, M]`) and keep code device-agnostic.
- Read parameters from `configs/*.yaml` instead of hardcoding tickers, lookbacks, or fee tiers.

---

## Primary Outputs & Handoff

- **Outputs:** Clean, formatted Python modules (`black` / `ruff`, line length `100`) under `src/neuralfactor/`.
- **Handoff Target:** [Tester](tester.md) (for causal, split-gap, gradient, and edge-case verification).

---

## Recommended Skills

- [py-code](../skills/py-code/SKILL.md) — Python, PyTorch, ML pipeline, and data standards.
- [tdd](../skills/tdd/SKILL.md) — Test-first red-green-refactor workflow.
- [diagnosing-bugs](../skills/diagnosing-bugs/SKILL.md) — Systematic root-cause debugging for NaNs or regressions.
- [improve-codebase-architecture](../skills/improve-codebase-architecture/SKILL.md) — Keep module boundaries deep and clean.
- [commit-workflow](../skills/commit-workflow/SKILL.md) — Small, reviewable atomic commits.
