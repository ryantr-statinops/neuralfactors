# Testing Strategy & Leakage Guards

Automated verification standards for NeuralFactor (`tests/`).

---

## 1. Test Markers & Execution

Markers registered in `pyproject.toml`:
- `@pytest.mark.quick`: Fast unit tests (config validation, tensor shapes, synthetic leakage checks). Must finish in seconds.
- `@pytest.mark.slow`: Multi-epoch training convergence or full backtest integration tests.

```bash
# Run all tests
uv run pytest

# Run only quick tests during rapid iteration
uv run pytest -m quick
```

---

## 2. Mandatory Leakage & Causality Tests

Every module in `data/` and `factors/` must include explicit anti-leakage tests:

1. **Future Perturbation Test (Causal Invariance):**
   - Given input series $P_{1:T}$, compute features $F(P_{1:T})$.
   - Perturb prices for $t > t_0$ (e.g., multiply $P_{t_0+1:T}$ by `10.0`).
   - **Assert:** `F(P_perturbed).loc[:t_0] == F(P_original).loc[:t_0]` within floating-point tolerance (`1e-6`).
2. **Purge & Embargo Gap Test (`PurgedGroupTimeSeriesSplit`):**
   - For every fold `(train_idx, test_idx)`:
   - **Assert:** `min(test_dates) - max(train_dates) >= horizon_days + embargo_days` (in trading days / index steps).
   - **Assert:** No overlap between `train_idx` and `test_idx`.
3. **Cross-Sectional Standardization Test:**
   - Perturb a single asset's factor or drop an asset at $t_1 \neq t_0$.
   - **Assert:** Cross-sectional z-scores at $t_0$ remain identical.

---

## 3. Model & Optimizer Sanity Tests

- **Shape & Masking:** Verify `NeuralFactorNet` accepts variable valid asset masks `[B, N]` without leaking masked (`False`) entries into cross-sectional mean/std calculations.
- **Gradient Flow:** Verify non-zero gradients on `dcn`, `film`, and `head` parameters under both `pearson_ic` and `soft_rank_spearman`.
- **QP Feasibility:** Verify `portfolio.py` satisfies $|\sum w_i| \le 10^{-6}$ when `dollar_neutral: true` and $|w_i| \le \text{max\_position}$ (`0.20`).
