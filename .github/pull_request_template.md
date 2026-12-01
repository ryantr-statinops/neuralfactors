## Description
<!-- Provide a brief summary of what this PR introduces or fixes. -->

## Changes Checklist
- [ ] Code follows project style guidelines (`uv run black .`, `uv run ruff check . --fix`).
- [ ] Unit tests added or updated in `tests/`.
- [ ] No lookahead bias or data leakage introduced (all feature scalers and rolling metrics use point-in-time causal data).
- [ ] No raw data files (`.parquet`, `.csv`), checkpoints (`.pth`), or cache artifacts committed.
- [ ] Documentation updated if public interfaces or specs changed.

## Testing Verification
<!-- Describe the tests executed and their outcomes. -->
```bash
uv run pytest
```
