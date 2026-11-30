# Module 03: Cross-Sectional Ranking

## Goal
Generate clean, calibrated cross-sectional alpha scores for asset selection across the target universe.

## The Problem
Predicting absolute asset returns via regression (MSE/MAE) forces models to overfit rare extreme outliers. In quantitative portfolio construction, only relative ordering (ranking) across the cross-section matters.

## Inputs
- Modulated and crossed factors from Modules 01 & 02 for all $N$ assets at timestamp $t$.
- Realized forward cross-sectional returns: $y_t \in \mathbb{R}^N$.

## Mechanism
- **Differentiable Rank / Correlation Loss:**
  Directly optimize the sample Pearson or Spearman correlation with forward cross-sectional returns:

```math
\mathcal{L}_{\text{IC}} = - \frac{\sum (\hat{y} - \bar{\hat{y}})(y - \bar{y})}{\sqrt{\sum (\hat{y} - \bar{\hat{y}})^2 \sum (y - \bar{y})^2}}
```

- **ListNet / Pairwise Loss Alternative:**
  Penalize inverted ordering between asset pairs, with highest weight placed on top and bottom percentiles.

## Outputs
- Standardized cross-sectional alpha scores ($z$-score or percentile $[0, 1]$) per asset at each timestamp $t$.
- Quantile spread diagnostics (top quintile vs bottom quintile performance).
- Rolling Information Coefficient (IC) and Information Ratio (IR).
