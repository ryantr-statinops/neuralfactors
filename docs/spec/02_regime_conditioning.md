# Module 02: Conditional Factor Intelligence

## Goal
Map out how macro, liquidity, and volatility regimes govern factor behavior, determining when signals perform, decay, or invert.

## The Problem
Factors exhibit non-stationary alpha. A momentum or value factor may deliver positive Information Coefficients (IC) during easing cycles with low volatility, only to suffer severe drawdowns during liquidity crunches or market inflection points.

## Inputs
- Asset factor vector: $X_{i, t} \in \mathbb{R}^K$.
- Market context vector: $Z_t \in \mathbb{R}^M$.
  - Yield curve slope (e.g. 10Y minus 2Y Treasury constant maturity).
  - Market index realized volatility / implied volatility proxy (e.g. 21-day rolling RV, VIX).
  - Market breadth (% of universe trading above 50-day / 200-day SMA).
  - Aggregate liquidity indicator (e.g. market-wide Amihud illiquidity index).

## Point-in-Time Discipline for Context Vector $Z_t$

> [!IMPORTANT]
> To prevent lookahead bias (leakage), $Z_t$ must be strictly causal and backward-looking:
> 1. **No In-Sample Thresholds:** Regimes (such as Bull/Bear or High/Low Volatility) cannot be defined using full-dataset quantiles or hindsight clustering.
> 2. **Rolling Estimation Windows:** Every percentile, mean, or standard deviation transformation applied to macro variables must use rolling lookback windows $[t-W, t]$ (e.g. $W = 252$ trading days) or expanding history available strictly up to timestamp $t$.
> 3. **Walk-Forward Regime Models:** If an unsupervised clustering model (e.g. Hidden Markov Model or Gaussian Mixture) is used to detect discrete regimes, it must be fitted iteratively within the walk-forward training split without seeing evaluation fold data.

## Mechanism
- **Feature-wise Linear Modulation (FiLM):**
  A dedicated context sub-network processes $Z_t$ to compute per-feature scale ($\gamma$) and shift ($\beta$) parameters:

```math
\gamma(Z_t), \beta(Z_t) = \text{MLP}_{\text{gate}}(Z_t)
```
```math
\tilde{X}_{i, t} = \gamma(Z_t) \odot X_{i, t} + \beta(Z_t)
```

- **Dynamic Signal Modulation:**
  This allows macro conditions to dynamically amplify, mute, or invert specific asset factors before cross-interaction modeling, maintaining parameter efficiency without training disconnected models per regime.

## Outputs
- Factor sensitivity curves across continuous macro dimensions (e.g. sensitivity to rising interest rates or elevated VIX).
- Regime-conditioned performance attribution (evaluated strictly out-of-sample).
- Time-varying dynamic factor weight trajectories.

---

## Architectural Visualization

![FiLM Context Gating Architecture](../assets/film_gating.drawio.svg)
