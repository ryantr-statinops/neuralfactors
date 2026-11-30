# Module 01: Factor Interaction Discovery

## Goal
Identify which factor pairs or groups form predictive non-linear interactions without relying on manual trial-and-error.

## The Problem
Linear factor models assume factors are independent additive terms:

```math
r_{i, t+1} = \alpha_i + \sum_{k=1}^K \beta_{i,k} \cdot f_{k,t} + \epsilon_{i, t+1}
```

In reality, individual factor signals change behavior depending on other factor values. For example, high momentum with low volatility produces a much more resilient signal than high momentum with high volatility.

## Inputs
- Cross-sectional factor matrix: $X_t \in \mathbb{R}^{N \times K}$ ($N$ assets, $K$ base factors).
- Forward target: $y_{t+1}$ (e.g. forward 5-day cross-sectional return).

## Mechanism
- **Explicit Cross Layers (inspired by DCN-v2):**
  Learns degree-2, degree-3 feature crosses explicitly:

```math
x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l
```

- **Second-Order Attribution:**
  Measures interaction strength between factor $f_a$ and factor $f_b$ using gradient cross-derivatives or path-based attributions:

```math
\text{Interaction}(f_a, f_b) = \mathbb{E} \left[ \left| \frac{\partial^2 \hat{r}}{\partial f_a \partial f_b} \right| \right]
```

## Outputs
- Factor-to-factor interaction matrix (heatmap of interaction strength).
- Ranked list of high-conviction interaction pairs.
- Out-of-sample Information Coefficient (IC) comparing combined interaction vs individual base factors.

---

## Architectural Visualization

![Bilinear Cross Layer & Interaction Heatmap](../assets/factor_interaction.drawio.svg)
