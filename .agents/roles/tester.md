# Role: Tester (`role:tester`)

**Rotation Position:** `3 / 4` ([Researcher](researcher.md) $\to$ [Implementer](implementer.md) $\to$ `Tester` $\to$ [Reviewer](reviewer.md))

---

## Trigger Tasks

- Creating or extending automated test suites under `tests/`.
- Validating point-in-time causality, numerical accuracy, tensor shapes, and optimizer constraints.
- Stress-testing edge cases (missing tickers, warmup windows, zero-variance cross-sections).

---

## Responsibilities

- Write unit and integration tests under `tests/` (`@pytest.mark.quick` / `@pytest.mark.slow`) matching source module structure.
- Implement **leakage guard tests** (verifying future price/macro perturbations do not alter features at $\le t_0$).
- Verify that `PurgedGroupTimeSeriesSplit` strictly enforces `gap >= horizon_days + embargo_days`.
- Validate finite, non-zero gradient flow and `gradcheck` through custom ranking losses and 2nd-order interaction layers.
- Verify QP portfolio constraints ($|\sum w_i| \le 10^{-6}$ when dollar-neutral, $|w_i| \le \text{max\_position}$).

---

## Primary Outputs & Handoff

- **Outputs:** Passing test suites (`test_*.py`) and reusable fixtures (`tests/conftest.py`) verified via `uv run pytest`.
- **Handoff Target:** [Reviewer](reviewer.md) (with observed test results).

---

## Recommended Skills

- [tdd](../skills/tdd/SKILL.md) — Test-driven design, mocking boundaries, and test quality.
- [py-code](../skills/py-code/SKILL.md) — Testing conventions and leakage test patterns (`references/test.md`).
- [blast-radius](../skills/blast-radius/SKILL.md) — Contract and downstream impact verification.
