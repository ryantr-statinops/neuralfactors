# Milestone 2: PyTorch Dataset, Baselines & FiLM Conditioning (Weeks 2–3)

**Goal:** Establish cross-sectional batching, linear/MLP baselines, Pearson IC loss, and causal FiLM regime conditioning.

---

## Tasks

- [ ] **M2.1 Cross-Sectional Dataset (`src/neuralfactor/data/dataset.py`):**
  - Yield `(x_t, z_t, y_t, mask_t)` with shapes `[N, K]`, `[M]`, `[N]`, `[N]`.
- [ ] **M2.2 Pearson IC Loss (`src/neuralfactor/models/losses.py`):**
  - Implement masked cross-sectional Pearson correlation loss with numerical stability `eps`.
- [ ] **M2.3 Baselines (`A0` Ridge, `A1` MLP):**
  - Train and evaluate `A0` and `A1` across purged walk-forward folds as reference OOS IC benchmarks.
- [ ] **M2.4 Macro Context (`src/neuralfactor/factors/context.py`):**
  - Implement causal `realized_vol_regime`, `yield_curve_slope`, and `liquidity_stress` strictly over `[t-W, t]`.
- [ ] **M2.5 FiLM Layer (`src/neuralfactor/models/film.py`):**
  - Implement `FiLMGenerator` (`[B, M] -> gamma [B, K], beta [B, K]`) initialized near identity ($\gamma \approx 1, \beta \approx 0$).
- [ ] **M2.6 Training & FiLM Visualization (`src/neuralfactor/viz/training.py`):**
  - Plot train/val loss & Rank IC curves, macro context $Z_t$ series, and FiLM $\gamma(Z_t), \beta(Z_t)$ distributions by regime.
  - Log `A0`/`A1` parent runs and nested fold child runs via `MLflowLogger`.

---

## Go/No-Go Gate (M2)

1. Future macro perturbation test passes for all `context_factors`.
2. `A0` and `A1` baseline OOS IC metrics logged in `docs/plan/research_log/`.
3. FiLM layer passes shape, masking, and gradient-flow unit tests.
