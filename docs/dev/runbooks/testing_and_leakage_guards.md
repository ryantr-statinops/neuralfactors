# Testing Strategy & Leakage Guards

Automated verification standards for NeuralFactor (`tests/`).

---

## 1. Five-Tier Test Architecture (`tests/`)

| Tier | Directory | Scope |
|---|---|---|
| **Unit** | `tests/unit/{data,factors,models}/` | Schema, adapters, causal factors, DCN/FiLM/losses/baselines |
| **Invariants** | `tests/invariants/` | Purged + embargoed CV splits (`purge_days >= horizon_days`), QP feasibility |
| **PoC Research** | `tests/poc/` | Walk-forward A0–A4 ablations, 2nd-order discovery, net-of-cost backtest, tracking, viz |
| **Integration** | `tests/integration/` | YAML config validation, `ArtifactBundle` round-trip, AST layer & DAG boundary checks |
| **Application** | `tests/application/{sdk,cli,api}/` | `AlphaEngine` SDK, `neuralfactor` CLI, FastAPI `/v1/alpha/predict` |

See [tests/README.md](../../../tests/README.md) for the test suite index.

---

## 2. Test Markers & Execution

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

## 3. Architectural Boundary Guard (`test_architecture_boundaries.py`)

`tests/integration/test_architecture_boundaries.py` parses every Python file under `src/poc/` with `ast` to enforce:
1. **Strict Layer Boundary:** No module in `src/poc/` imports `application` (or legacy `neuralfactor`).
2. **Acyclic Internal PoC DAG:** `models/`, `data/`, and `factors/` never import upstream `evaluation/`, `backtest/`, `artifacts/`, `tracking/`, or `viz/`.

---

## 4. Mandatory Leakage & Causality Tests

Every module in `poc/data/` and `poc/factors/` must include explicit anti-leakage tests:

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

## 5. Model & Optimizer Sanity Tests

- **Shape & Masking:** Verify `NeuralFactorNet` accepts variable valid asset masks `[B, N]` without leaking masked (`False`) entries into cross-sectional mean/std calculations.
- **Gradient Flow:** Verify non-zero gradients on `dcn`, `film`, and `head` parameters under both `pearson_ic` and `soft_rank_spearman`.
- **QP Feasibility:** Verify `portfolio.py` satisfies $|\sum w_i| \le 10^{-6}$ when `dollar_neutral: true` and $|w_i| \le \text{max\_position}$ (`0.20`).
