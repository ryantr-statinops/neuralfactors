# Python Testing Rules

Testing conventions for `tests/` in NeuralFactor.

---

## Markers & Commands

- `@pytest.mark.quick`: Fast deterministic unit tests (config schema, tensor shapes, synthetic leakage checks).
- `@pytest.mark.slow`: Multi-epoch training convergence or full backtest integration runs.

```bash
uv run pytest -m quick
uv run pytest
```

---

## Mandatory Test Categories

| Category | What to Verify |
|---|---|
| **Config & Schema** | Required YAML keys, `purge_days >= horizon_days`, fee bounds |
| **Causal Invariance** | Perturbing prices/macro values for $t > t_0$ leaves features at $\le t_0$ identical (`1e-6`) |
| **Split Integrity** | `min(test_dates) - max(train_dates) >= horizon_days + embargo_days`; zero overlap |
| **Cross-Sectional Norm** | Modifying/masking an asset at $t_1 \neq t_0$ does not alter z-scores at $t_0$ |
| **Model & Gradients** | Masked `[B, N, K]` forward pass, finite non-zero gradients, `gradcheck` on small synthetic tensors |
| **QP Feasibility** | $|\sum w_i| \le 10^{-6}$ (when `dollar_neutral: true`) and $|w_i| \le \text{max\_position}$ |
