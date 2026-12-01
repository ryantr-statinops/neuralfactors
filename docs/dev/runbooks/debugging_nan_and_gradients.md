# Debugging Numerical Stability & Gradients

Checklist for diagnosing `NaN` values, collapsed cross-sectional predictions, or unstable gradients in NeuralFactor.

---

## 1. Cross-Sectional Loss `NaN` (`pearson_ic` / `soft_rank_spearman`)

| Symptom | Root Cause | Mitigation |
|---|---|---|
| `NaN` in `pearson_ic` | Zero variance in predictions ($\text{std}(\hat{r}) = 0$) or targets at date $t$ | Add `eps = 1e-8` to denominator; skip/zero loss on dates with `< 3` valid assets |
| `NaN` or vanishing gradients in `soft_rank_spearman` | `temperature` ($\tau$) too small causing sigmoid saturation | Start with `configs/model.yaml` default `temperature: 0.1`; check pairwise difference magnitudes before sigmoid |
| Loss oscillates wildly | `batch_size: 1` (single cross-section) on small $N = 9$ ETFs | Accumulate gradients over multiple dates or tune `learning_rate` / `weight_decay` |

---

## 2. FiLM Conditioning Collapse

- **Symptom:** $\gamma(Z_t) \to 0$ across all regimes, silencing $X_{i,t}$.
- **Check:** Log `gamma.mean()`, `gamma.std()`, and `beta.abs().mean()` per epoch.
- **Standard Practice:** Parameterize scaling around identity ($\gamma(Z_t) = 1 + \Delta\gamma(Z_t)$ initialized near zero) so initial forward pass behaves like an unmodulated cross network.

---

## 3. Second-Order Interaction Extraction (`discovery.py`)

When computing:

```math
I_{a,b} = \frac{1}{N} \sum_{i=1}^N \left| \frac{\partial^2 \hat{r}_i}{\partial f_a \partial f_b} \right|
```

1. Ensure `create_graph=True` on the first `torch.autograd.grad` call; otherwise the second derivative returns `None` or zero.
2. Verify smooth activations (`GELU` in `configs/model.yaml`) — piecewise linear activations (`ReLU`) have zero second derivative almost everywhere.
3. Run `torch.autograd.gradcheck` on small synthetic `[1, 4, 3]` inputs in `float64` when modifying `dcn.py` or `film.py`.
