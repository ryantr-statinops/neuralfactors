# Model I/O and Tensor Shape Contract

All PyTorch modules in `src/neuralfactor/models/` must follow uniform tensor shapes, dtypes, and shape-comment annotations.

---

## 1. Standard Dimension Symbols

| Symbol | Meaning | Typical Value (MVP) |
|---|---|---|
| `B` | Number of cross-sectional dates in a batch | `1` (per `configs/model.yaml`) or `T_batch` |
| `N` | Number of assets in universe at timestamp $t$ | `9` (`liquid_etfs`) |
| `K` | Number of asset-level factors $X_{i,t}$ | `6` (per `configs/factors.yaml`) |
| `M` | Number of macro/regime context features $Z_t$ | `3` (per `configs/factors.yaml`) |
| `D` | Hidden / residual representation dimension | `64` or `128` |

---

## 2. Module I/O Signatures

### `FiLMGenerator` (`models/film.py`)
- **Input:** `z: Tensor` `# [B, M]`
- **Output:** `(gamma, beta)` where `gamma: Tensor` `# [B, K]` and `beta: Tensor` `# [B, K]`
- **Modulation:** `x_mod = gamma.unsqueeze(1) * x + beta.unsqueeze(1)` `# [B, N, K]`

### `CrossNetwork` (`models/dcn.py`)
- **Input:** `x0: Tensor` `# [B, N, K]` (or flattened `# [B*N, K]`)
- **Output:** `h_dcn: Tensor` `# [B, N, K]`
- **Invariant:** Cross layers preserve feature dimension `K` so $W_l \in \mathbb{R}^{K \times K}$ (or low-rank factors) remain directly inspectable.

### `NeuralFactorNet` (`models/net.py`)
- **Inputs:**
  - `x: Tensor` `# [B, N, K]` — cross-sectional asset factors
  - `z: Tensor` `# [B, M]` — causal macro context
  - `mask: BoolTensor | None` `# [B, N]` — `True` for valid tradable assets at date $t$
- **Output:** `scores: Tensor` `# [B, N]` — cross-sectional alpha scores $\hat{r}_{i,t+1}$

### `losses.py` (`pearson_ic`, `soft_rank_spearman`)
- **Inputs:** `preds: Tensor` `# [B, N]`, `targets: Tensor` `# [B, N]`, `mask: BoolTensor | None` `# [B, N]`
- **Output:** scalar loss `Tensor` `# []` (negative mean cross-sectional correlation across valid assets).

---

## 3. Dtype, Device & Gradient Rules

1. **Dtype:** `torch.float32` for model weights and forward/backward passes; `torch.bool` for asset masks.
2. **Device:** Resolved via `training.device: auto` (`cuda` if available else `cpu`). Modules must never hardcode `.cuda()`.
3. **Second-Order Gradients:** For `engine/discovery.py` Hessian/interaction extraction ($\frac{\partial^2 \hat{r}}{\partial f_a \partial f_b}$), inputs `x` require `requires_grad_(True)` and activations must be twice-differentiable (`GELU` satisfies this; avoid non-smooth `ReLU` when computing 2nd-order derivatives).
