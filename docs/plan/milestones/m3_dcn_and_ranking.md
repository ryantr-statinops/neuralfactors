# Milestone 3: DCN-v2 Cross Layers & Ranking Engine (Week 4)

**Goal:** Implement explicit bilinear cross layers, composite `NeuralFactorNet`, differentiable Soft-Rank Spearman loss, and second-order interaction discovery.

---

## Tasks

- [x] **M3.1 Cross Network (`src/poc/models/dcn.py`):**
  - Implement `CrossNetwork` supporting full-rank and optional low-rank (`cross_rank`) bilinear interactions.
- [x] **M3.2 Composite Model (`src/poc/models/net.py`):**
  - Wire FiLM modulation -> DCN-v2 stream + optional MLP residual stream -> ranking head (`GELU` activation).
- [x] **M3.3 Soft-Rank Spearman Loss (`src/poc/models/losses.py`):**
  - Implement pairwise sigmoid soft-ranking loss with `temperature: 0.1` and asset masking.
- [x] **M3.4 Interaction Discovery & Ranking (`src/poc/evaluation/discovery.py`, `src/application/sdk/ranking.py`):**
  - Extract $\frac{1}{N} \sum_i |\frac{\partial^2 \hat{r}_i}{\partial f_a \partial f_b}|$ and export interaction matrix / heatmap data.
- [x] **M3.5 Interaction & OOS IC Visualization (`src/poc/viz/interactions.py`):**
  - Plot 2nd-order DCN interaction heatmaps (overall & per-regime), rolling/cumulative OOS Rank IC, and quantile spread charts.
  - Log `A2` vs `A3` fold diagnostics and figures to MLflow.

---

## Go/No-Go Gate (M3)

1. `torch.autograd.gradcheck` passes on small synthetic inputs for `dcn.py` and `film.py`.
2. Second-order interaction matrix is symmetric (within float tolerance) and non-degenerate.
3. Both `A2` (`dcn_only`) and `A3` (`dcn_film`) train stably without `NaN` losses.
