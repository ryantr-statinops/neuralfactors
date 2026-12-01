---
name: py-code
description: Python ML and quantitative data engineering for NeuralFactor (PyTorch, pandas, NumPy, SciPy, PyArrow, YAML configs). Use when writing, modifying, or reviewing Python modules under src/neuralfactor/ and tests/.
metadata:
  source: adapted from kimnt93/swe-skills (py-code)
  group: language
---

# Python & PyTorch Engineering (`NeuralFactor`)

Entry point for Python work in `src/neuralfactor/` and `tests/`. Read the matching reference before writing non-trivial ML or test code:

| Task | Reference |
|---|---|
| Data pipelines, causal features, splits, training & evaluation | [ml](references/ml.md) |
| Unit tests, `@pytest.mark.quick/slow`, leakage & gradient checks | [test](references/test.md) |

---

## Rules That Always Apply

- **Stack (`pyproject.toml`):** Python `>=3.10`, `torch >= 2.0`, `numpy`, `pandas >= 2.0`, `scipy`, `pyarrow`, `pyyaml`. Managed with `uv` (`uv.lock`). Do **not** add new dependencies without explicit approval (`ADR-0003`).
- **Formatting & Linting:** `line-length = 100` (`black` and `ruff` rules `E, W, F, I, UP, B`).
- **Package DAG (`docs/dev/architecture/module_dependency_graph.md`):**
  - `data` -> `factors` -> `models` -> `engine` -> `backtest`.
  - Keep `models/` pure `torch.nn` (no ticker strings, file paths, or YAML parsing inside `nn.Module`).
- **Tensor Shape Comments:** Annotate non-obvious tensors with explicit dimensions (`# [N, K]`, `# [B, N, K]`, `# [B, M]`).
- **Vectorization & Device Safety:** Vectorize cross-sectional operations in pandas/PyTorch; never hardcode `.cuda()`.
- **Config-Driven:** Inject parameters from `configs/*.yaml`; never hardcode universe tickers, lookbacks, or fee tiers.

---

## Verify

```bash
uv run black --check .
uv run ruff check .
uv run pytest
```
