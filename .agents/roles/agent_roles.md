# Agent Roles & Task Rotation

Agents rotate across specialized roles depending on the task type at hand. Each task transitions through a defined lifecycle: **Spec & Research $\to$ Implementation $\to$ Testing $\to$ Review & Verification**.

```
[Researcher] ──► [Implementer] ──► [Tester] ──► [Reviewer]
(Spec & Math)    (PyTorch/Code)   (Leak & Unit)  (CI & Merge)
```

---

## 1. Researcher (`role:researcher`)
- **Trigger Tasks:** Designing factor formulas, defining macro regime features, formulating loss functions, or updating specifications.
- **Responsibilities:**
  - Verify economic and statistical rationale of proposed factors.
  - Define exact mathematical formulas and tensor shapes.
  - Specify rolling lookback windows $[t-W, t]$ ensuring point-in-time causality.
- **Outputs:** Updated specifications in `docs/spec/` or YAML configurations in `configs/`.

---

## 2. Implementer (`role:implementer`)
- **Trigger Tasks:** Writing library source code, neural network layers, data splitters, and portfolio optimizers.
- **Responsibilities:**
  - Implement PyTorch modules (`nn.Module`), data loaders, and numerical routines.
  - Adhere to the established repository layout under `src/neuralfactor/`.
  - Ensure vectorized batch operations without inefficient Python loops over assets.
- **Outputs:** Source code in `src/neuralfactor/` (`data/`, `factors/`, `models/`, `engine/`, `backtest/`).

---

## 3. Tester (`role:tester`)
- **Trigger Tasks:** Creating test suites, validating numerical accuracy, testing tensor dimensions, and stress-testing edge cases.
- **Responsibilities:**
  - Write automated tests under `tests/` matching source module structure.
  - Implement **leakage guard tests** (verifying no future timestamps leak into feature matrices).
  - Verify that purged walk-forward splits enforce `gap >= horizon + embargo`.
  - Validate gradient flow through custom ranking losses (no NaN/Inf gradients).
- **Outputs:** Unit tests (`test_*.py`), integration tests, and test fixtures in `tests/conftest.py`.

---

## 4. Reviewer (`role:reviewer`)
- **Trigger Tasks:** Pre-commit audit, pull request review, CI failure triage, and git hygiene enforcement.
- **Responsibilities:**
  - Verify formatting and linting (`ruff check .`, `black --check .`).
  - Ensure zero raw data files (`.parquet`, `.csv`) or checkpoints (`.pth`) are staged.
  - Verify all tests pass across target Python versions.
  - Confirm commit messages adhere to Conventional Commits.
- **Outputs:** Review approvals, refactoring recommendations, or merge execution.

---

## Task Rotation Workflow

| Task Category | Primary Role | Secondary / Handoff Role | Verification Gate |
|---|---|---|---|
| **New Factor / Regime Feature** | `researcher` | `implementer` $\to$ `tester` | Causal test verifies no future data access |
| **New Model Layer / Loss** | `implementer` | `tester` $\to$ `reviewer` | Gradient check + unit tests pass |
| **Data Splitter / Pipeline** | `implementer` | `tester` $\to$ `reviewer` | Purging & embargo gap tests pass |
| **Optimization / Backtest** | `implementer` | `tester` $\to$ `reviewer` | Transaction costs & turnover penalization verified |
| **Bug Fix / Refactoring** | `implementer` | `tester` $\to$ `reviewer` | Regression tests pass without breaking APIs |

---

## Recommended Skills by Role

| Role | Skills (`.agents/skills/`) |
|---|---|
| `researcher` | `grill-with-docs`, `docs-sync` |
| `implementer` | `py-code`, `tdd`, `diagnosing-bugs`, `improve-codebase-architecture`, `commit-workflow` |
| `tester` | `tdd`, `py-code`, `blast-radius` |
| `reviewer` | `deslop`, `code-review`, `blast-radius`, `docs-sync`, `commit-workflow` |
