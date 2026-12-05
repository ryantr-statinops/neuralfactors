# Module 01: Factor Interactions

## Objective
Compute non-linear factor interactions directly using explicit cross layers instead of manual trial-and-error feature engineering.

## Problem Statement
Standard linear factor models assume factors are independent and additive:

```math
r_{i, t+1} = \alpha_i + \sum_{k=1}^K \beta_{i,k} \cdot f_{k,t} + \epsilon_{i, t+1}
```

In practice, factor effects are conditional on other factors. For example:
- High momentum with low volatility yields stable positive returns.
- High momentum with high volatility frequently suffers severe reversals.

Linear regressions cannot capture these multiplicative interactions without manual product terms $f_a \cdot f_b$, which scales quadratically $O(K^2)$ and overfits easily.

## Inputs & Outputs
- **Input Tensor:** Cross-sectional factor matrix $X_t \in \mathbb{R}^{N \times K}$ ($N$ assets, $K$ standardized base factors).
- **Target Tensor:** Forward cross-sectional returns $y_{t+1} \in \mathbb{R}^N$ (e.g., 5-day forward return).
- **Outputs:**
  - Interaction-augmented factor representation $x_L \in \mathbb{R}^{N \times K}$.
  - Second-order factor interaction matrix $\mathcal{I} \in \mathbb{R}^{K \times K}$.

## Mechanism

### 1. Explicit Cross Network (DCN-v2 Formulation)
The model processes the base factor vector $x_0 = X_{i, t}$ through $L$ cross layers:

```math
x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l
```

where:
- $x_l \in \mathbb{R}^K$ is the output of layer $l$.
- $W_l \in \mathbb{R}^{K \times K}$ (matrix form) or $W_l \in \mathbb{R}^K$ (vector form) is the learnable weight.
- $b_l \in \mathbb{R}^K$ is the bias vector.
- $\odot$ denotes element-wise (Hadamard) product.

Each layer increases the polynomial interaction degree by 1. A 2-layer cross network captures explicit degree-2 (pairs) and degree-3 (triplets) factor interactions while keeping the parameter count linear in $K$.

### 2. Second-Order Interaction Attribution
To extract and visualize which factor pairs $(f_a, f_b)$ drive the prediction, we evaluate the cross-derivative:

```math
\mathcal{I}(f_a, f_b) = \frac{1}{N} \sum_{i=1}^N \left| \frac{\partial^2 \hat{r}_i}{\partial f_{a, i} \partial f_{b, i}} \right|
```

In linear models, $\frac{\partial^2 \hat{r}}{\partial f_a \partial f_b} = 0$. In NeuralFactor, non-zero values directly quantify the interaction magnitude between any two factors.

---

## Architectural Diagram

![Bilinear Cross Layer & Interaction Heatmap](../assets/factor_interaction.drawio.svg)

---

## References

1. **Wang, R., Shivanna, R., Cheng, D., Jain, S., Lin, D., Hong, L., & Chi, E. (2021).** *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems.* Proceedings of the Web Conference (WWW '21).
2. **Gu, S., Kelly, B., & Xiu, D. (2020).** *Empirical Asset Pricing via Machine Learning.* The Review of Financial Studies, 33(5), 2223–2273.
3. **Fama, E. F., & French, K. R. (1992, 2015).** *The Cross-Section of Expected Stock Returns* / *A Five-Factor Asset Pricing Model.* Journal of Finance / Journal of Financial Economics.
