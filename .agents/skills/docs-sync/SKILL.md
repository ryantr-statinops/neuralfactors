---
name: docs-sync
description: "Keep NeuralFactor docs/ aligned with code and config changes: compare the git diff against docs/dev/, docs/plan/, and docs/spec/, update affected contracts or milestone checklists, and verify all links and commands."
metadata:
  source: adapted from kimnt93/swe-skills (docs-sync)
  group: process
---

# Docs Sync

Every implementation or config change can affect contracts, runbooks, or milestone status in `docs/`. Compare the diff against existing documentation and update only what changed.

| Task | Reference |
|---|---|
| Where each kind of documentation lives in `docs/` | [layout](references/layout.md) |

---

## Steps

1. **Compare:** Inspect `git diff <base>...HEAD` (or working tree diff) and check which `configs/*.yaml`, public module signatures in `src/neuralfactor/`, CLI entrypoints, or milestone tasks changed.
2. **Update Targeted Docs:**
   - **Data / Tensor / Config contract changed:** Update the corresponding file in `docs/dev/contracts/`.
   - **Setup / Testing / Debugging command changed:** Update `docs/dev/runbooks/` or `CONTRIBUTING.md`.
   - **Milestone task completed:** Check off the completed item in `docs/plan/milestones/m*.md` and update `docs/plan/README.md` status if a gate passed.
   - **Internal-only refactor or test addition:** No doc edit needed unless public behavior or commands changed.
3. **Keep Indexes True:** If a new doc file is added, add its link to the directory's `README.md`.
4. **Verify:** Check all modified markdown relative links, ensure math uses ```` ```math ```` blocks (never `$$`), and run `uv run pytest`, `uv run ruff check .`, `uv run black --check .`.
5. **Commit:** Commit documentation updates separately using Conventional Commits (`docs(<scope>): ...`).
