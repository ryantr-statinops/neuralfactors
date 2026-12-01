# Roles Index

Agent persona definitions, responsibilities, and task lifecycle rotation. Each task transitions through four roles: **Researcher $\to$ Implementer $\to$ Tester $\to$ Reviewer**.

```text
[Researcher] ──► [Implementer] ──► [Tester] ──► [Reviewer]
(Spec & Math)    (PyTorch/Code)   (Leak & Unit)  (CI & Merge)
```

---

## Standalone Role Definitions

| Role | ID | Focus | File |
|---|---|---|---|
| **Researcher** | `role:researcher` | Factor math, causal windows $[t-W, t]$, specs, ADRs | [researcher.md](researcher.md) |
| **Implementer** | `role:implementer` | PyTorch modules, data pipelines, vectorized code | [implementer.md](implementer.md) |
| **Tester** | `role:tester` | Leakage guard tests, purged splits, gradient & QP checks | [tester.md](tester.md) |
| **Reviewer** | `role:reviewer` | Deslop, `ruff`/`black`/`pytest`, docs sync, commit & CI | [reviewer.md](reviewer.md) |

---

## Task Rotation Workflow

| Task Category | Primary Role | Secondary / Handoff Role | Verification Gate |
|---|---|---|---|
| **New Factor / Regime Feature** | `researcher` | `implementer` $\to$ `tester` | Causal test verifies no future data access |
| **New Model Layer / Loss** | `implementer` | `tester` $\to$ `reviewer` | Gradient check + unit tests pass |
| **Data Splitter / Pipeline** | `implementer` | `tester` $\to$ `reviewer` | Purging & embargo gap tests pass |
| **Optimization / Backtest** | `implementer` | `tester` $\to$ `reviewer` | Transaction costs & turnover penalization verified |
| **Bug Fix / Refactoring** | `implementer` | `tester` $\to$ `reviewer` | Regression tests pass without breaking APIs |
