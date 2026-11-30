# Module 02: Conditional Factor Intelligence

## Goal
Map out the macro, liquidity, and volatility regimes under which specific factors (or combinations) perform, decay, or invert.

## The Problem
Factors do not have stationary alpha. A factor can exhibit strong positive IC during easing cycles with low volatility, and then turn sharply negative during sudden liquidity crunches.

## Inputs
- Asset factor vector: $X_{i, t} \in \mathbb{R}^K$.
- Market context vector: $Z_t \in \mathbb{R}^M$.
  - Yield curve slope (e.g. 10Y - 2Y).
  - Market index realized volatility / implied volatility (VIX proxy).
  - Breadth (% of universe trading above 50-day / 200-day SMA).
  - Aggregate liquidity indicator (Amihud illiquidity index).

## Mechanism
- **Feature-wise Linear Modulation (FiLM):**
  A context sub-network takes $Z_t$ and outputs scaling and shifting parameters for the asset-level factor vector:

```math
\gamma(Z_t), \beta(Z_t) = \text{MLP}_{\text{gate}}(Z_t)
```
```math
\tilde{X}_{i, t} = \gamma(Z_t) \odot X_{i, t} + \beta(Z_t)
```

- This lets macro conditions dynamically amplify, mute, or invert specific factors without inflating model parameters.

## Outputs
- Factor sensitivity curves across macro dimensions.
- Regime-conditioned performance attribution (e.g. Bull vs Bear, Low-Vol vs High-Vol).
- Time-varying dynamic factor weights.
