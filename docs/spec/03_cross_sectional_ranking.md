# Module 03: Cross-Sectional Ranking

## Goal
Generate calibrated, standardized cross-sectional alpha scores for asset selection across the target universe.

## The Problem
Predicting absolute asset returns via regression losses (MSE/MAE) forces models to overfit rare extreme outliers (e.g. single-stock earnings gaps). In portfolio construction, relative ranking across the cross-section matters far more than point return accuracy.

## Inputs
- Modulated and crossed factors from Modules 01 & 02 across all $N$ assets at timestamp $t$.
- Realized forward cross-sectional returns: $y_t \in \mathbb{R}^N$ (e.g. forward 5-day excess return).

## Loss Formulations: Pearson vs. Differentiable Spearman

Because exact Spearman ranking relies on sorting (a step function with zero derivatives almost everywhere), exact Spearman correlation cannot be differentiated directly. NeuralFactor provides two principled alternatives:

### 1. Cross-Sectional Pearson Correlation Loss
When both model outputs $\hat{y}_t$ and labels $y_t$ are standardized cross-sectionally to zero mean and unit variance at each timestamp $t$, the sample Pearson correlation directly measures linear rank alignment:

```math
\mathcal{L}_{\text{Pearson-IC}} = - \frac{\sum_{i=1}^N (\hat{y}_{i, t} - \bar{\hat{y}}_t)(y_{i, t} - \bar{y}_t)}{\sqrt{\sum_{i=1}^N (\hat{y}_{i, t} - \bar{\hat{y}}_t)^2 \sum_{i=1}^N (y_{i, t} - \bar{y}_t)^2}}
```

### 2. Differentiable Soft-Rank Spearman Loss
To optimize non-linear ranking directly, we use a continuous relaxation of the ranking operator:
- **Pairwise Sigmoid Approximation:** Approximate the rank of asset $i$ relative to asset $j$ using a logistic sigmoid:

```math
\tilde{\text{rank}}_i = 1 + \sum_{j \ne i} \sigma\left(\frac{\hat{y}_i - \hat{y}_j}{\tau}\right)
```

  where $\tau > 0$ is a temperature hyperparameter controlling smoothness.
- **Differentiable Pearson on Soft-Ranks:** The standard Pearson correlation is then computed between soft-ranks $\tilde{\text{rank}}(\hat{y})$ and true ranks $\text{rank}(y)$, yielding a differentiable surrogate for Spearman's $\rho$.
- **ListNet / Top-$K$ Cross-Entropy:** Alternatively, softmax probability distributions over cross-sectional permutations are compared using KL divergence:

```math
P_{\hat{y}}(i) = \frac{\exp(\hat{y}_i / \tau)}{\sum_j \exp(\hat{y}_j / \tau)}, \quad \mathcal{L}_{\text{ListNet}} = - \sum_{i=1}^N P_y(i) \log P_{\hat{y}}(i)
```

## Outputs
- Standardized cross-sectional alpha scores ($z$-score or percentile $[0, 1]$) per asset at each timestamp $t$.
- Rolling out-of-sample Information Coefficient (IC) and Rank IC (Spearman $\rho$).
- Quantile spread diagnostics (e.g. Quintile 1 vs Quintile 5 spread returns).
