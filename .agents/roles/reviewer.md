# Role: Reviewer (`role:reviewer`)

**Rotation Position:** `4 / 4` ([Researcher](researcher.md) $\to$ [Implementer](implementer.md) $\to$ [Tester](tester.md) $\to$ `Reviewer`)

---

## Trigger Tasks

- Pre-commit diff cleanup and standards audit.
- Pull request review, CI failure triage, and git hygiene enforcement.
- Final documentation sync check before merging or pushing.

---

## Responsibilities

- Clean diff slop before final approval (remove dead code, leftover debug prints, and redundant comments).
- Verify formatting, linting, and test suite pass (`uv run black --check .`, `uv run ruff check .`, `uv run pytest`).
- Ensure zero raw data files (`.parquet`, `.csv`), model checkpoints (`.pth`, `.pt`), or cache artifacts are staged.
- Verify commit messages follow Conventional Commits and that `docs/` stays aligned with code/config changes.
- Confirm remote CI status when pushing approved changes.

---

## Primary Outputs & Handoff

- **Outputs:** Review findings, cleaned atomic commits, synced docs, or merge/push verification.
- **Handoff Target:** Complete (or back to [Implementer](implementer.md) / [Researcher](researcher.md) if defects or spec gaps are found).

---

## Recommended Skills

- [deslop](../skills/deslop/SKILL.md) — Pre-review diff cleanup.
- [code-review](../skills/code-review/SKILL.md) — Two-axis review (repo standards + correctness).
- [blast-radius](../skills/blast-radius/SKILL.md) — Cross-module risk check.
- [docs-sync](../skills/docs-sync/SKILL.md) — Keep `docs/` aligned with implementation.
- [commit-workflow](../skills/commit-workflow/SKILL.md) — Safe staging, commit hygiene, and CI verification.
