---
name: deslop
description: "Clean a diff before review: delete comments that restate code, dead code, debug output, unreasoned lint suppressions, and defensive checks for impossible states, and make commit/PR text plain. Use before every review and commit."
metadata:
  source: adapted from kimnt93/swe-skills (deslop)
  group: process
---

# Deslop

Scope: the files the caller names, else the diff against `main`, including the working tree.
Change only what the diff added or touched.

## Remove

| Kind | Python / Repo Standard |
|---|---|
| Debug output | Leftover `print(`, `breakpoint()`, `pdb` |
| Unreasoned suppression | Bare `# noqa`, `# type: ignore` without an explanation |
| Impossible-state guard | Redundant `if x is None` after boundary validation already guarantees non-null |
| Dead code | Unused functions, unused imports, commented-out code, unused parameters |
| Untracked TODO | `TODO` without context or milestone/issue reference |

**Comments:** Keep only non-obvious *why* comments (e.g., causal window alignment, tensor shape `# [B, N, K]`, unit notes, or numerical stability `eps` rationale). Delete comments that merely narrate the next line or phase markers (`# Step 1`). Preserve existing unrelated docstrings and comments.

## Prove

Re-run formatter, linter, and tests after cleanup:

```bash
uv run black --check .
uv run ruff check .
uv run pytest
```

A cleanup that changes behavior is not a cleanup: revert it.

## PR and Commit Text

Plain technical English following Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`): short sentences, no filler or hype, and no performance claims without OOS net-of-cost evidence.
