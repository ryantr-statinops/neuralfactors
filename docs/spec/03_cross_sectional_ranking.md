# Module 03: Cross-Sectional Ranking

## Objective
Train neural models to rank assets within each cross-section directly by maximizing rank correlation, avoiding the noise and outlier sensitivity of point regression losses.

## Problem Statement
Standard machine learning models predict future absolute return using Mean Squared Error (MSE):

```math
\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^N (\hat{r}_{i, t+1} - r_{i, t+1})^2
```

In financial returns, this approach has two major failure modes:
1. **Low Signal-to-Noise Ratio:** Daily single-stock returns are dominated by idiosyncratic noise and market-wide drift, not factor alpha.
2. **Outlier Distortion:** Extreme moves (e.g. 30% earnings surprises) dominate MSE gradients, forcing the model to fit tail anomalies at the expense of consistent relative ranking across the remaining 95% of the universe.

In cross-sectional equity trading, absolute point prediction is unnecessary; portfolio construction requires only relative rank ordering of assets at timestamp $t$.

## Inputs & Outputs
- **Inputs:** Modulated and crossed factors $\tilde{X}_t \in \mathbb{R}^{N \times K}$ from Modules 01 & 02 across $N$ assets at timestamp $t$.
- **Target:** Forward returns $y_t \in \mathbb{R}^N$ (e.g., 5-day forward return).
- **Output:** Calibrated cross-sectional alpha score $\hat{y}_t \in \mathbb{R}^N$ ($z$-scored across universe).

---

## Loss Formulations

Exact Spearman rank correlation relies on sorting, which is a step function with zero derivatives almost everywhere. NeuralFactor implements two differentiable rank objectives:

### 1. Cross-Sectional Pearson Correlation Loss (Differentiable IC)
When both predictions $\hat{y}_t$ and true returns $y_t$ are standardized to zero mean and unit variance cross-sectionally at each timestamp $t$, sample Pearson correlation directly aligns with linear ranking:

```math
\mathcal{L}_{\text{Pearson-IC}} = - \frac{\sum_{i=1}^N (\hat{y}_{i, t} - \bar{\hat{y}}_t)(y_{i, t} - \bar{y}_t)}{\sqrt{\sum_{i=1}^N (\hat{y}_{i, t} - \bar{\hat{y}}_t)^2 \sum_{i=1}^N (y_{i, t} - \bar{y}_t)^2}}
```

This loss is scale-invariant, computationally fast, and penalizes rank inversions directly without being distorted by market-wide market beta drift.

### 2. Differentiable Soft-Rank Spearman Loss
To optimize non-linear ranking directly, the discontinuous sorting operator is replaced by a continuous sigmoid relaxation:

- **Soft-Rank Approximation:** The rank of asset $i$ is approximated by summing pairwise sigmoid probabilities against all other assets:

```math
\tilde{\text{rank}}_i = 1 + \sum_{j \ne i} \sigma\left(\frac{\hat{y}_i - \hat{y}_j}{\tau}\right)
```

  where $\sigma(u) = \frac{1}{1 + e^{-u}}$ and $\tau > 0$ is a temperature parameter controlling smoothness.
- **Differentiable Rank Loss:** Pearson correlation is then evaluated between soft-ranks $\tilde{\text{rank}}(\hat{y})$ and the ground-truth integer ranks $\text{rank}(y)$:

```math
\mathcal{L}_{\text{Soft-Rank}} = - \rho_{\text{Pearson}}\left(\tilde{\text{rank}}(\hat{y}), \text{rank}(y)\right)
```

As $\tau \to 0$, soft-ranks converge to exact discrete ranks.

---

## References

1. **Grinold, R. C., & Kahn, R. N. (1999).** *Active Portfolio Management: A Quantitative Approach for Producing Superior Returns and Controlling Risk.* McGraw-Hill.
2. **Qin, T., Liu, T.-Y., & Li, H. (2010).** *A General Approximation Framework of Direct Optimization of Information Retrieval Measures.* Information Retrieval, 13(4), 375–397.
3. **Blondel, M., Teboul, O., Berthet, Q., & Djolonga, J. (2020).** *Fast Differentiable Sorting and Ranking.* International Conference on Machine Learning (ICML '20).
