# Module 02: Regime Conditioning

## Objective
Dynamically adjust factor sensitivities based on prevailing macro, liquidity, and volatility conditions without training separate siloed models per regime.

## Problem Statement
Factor performance is non-stationary and regime-dependent:
- Momentum factors generate strong Information Coefficients (IC) during low-volatility bull markets, but decay or invert during market stress.
- Value factors often underperform for extended periods during easing cycles and re-rate sharply during inflation/tightening shifts.

Fitting independent models for every arbitrary regime splits the dataset into small sample sizes and introduces regime-switching boundary errors.

## Inputs & Outputs
- **Asset Factors:** $X_{i, t} \in \mathbb{R}^K$ (standardized asset-level factor vector).
- **Macro Context Vector:** $Z_t \in \mathbb{R}^M$ (strictly causal market features):
  1. `yield_spread_10y_2y`: 10Y minus 2Y Treasury constant maturity yield spread.
  2. `market_realized_vol_21d`: 21-day rolling realized volatility of the benchmark index (SPY).
  3. `market_breadth_sma50`: Fraction of universe trading above their 50-day simple moving average.
  4. `aggregate_illiquidity_20d`: 20-day rolling market-wide average Amihud illiquidity index.
- **Output:** Conditioned factor vector $\tilde{X}_{i, t} \in \mathbb{R}^K$.

## Point-in-Time Discipline for Context Vector $Z_t$

> [!IMPORTANT]
> To prevent lookahead bias (data leakage), $Z_t$ must be strictly causal:
> 1. **No Full-Sample Normalization:** Z-scores or percentile ranks for macro variables must be computed over a rolling lookback window $[t-W, t]$ (e.g., $W = 252$ trading days), never over the entire historical dataset.
> 2. **No Hindsight Regime Labels:** Regimes cannot be labeled using post-hoc clustering over future data. If an unsupervised regime model (e.g., HMM) is used, it must be fit strictly on the training fold.

## Mechanism: Feature-wise Linear Modulation (FiLM)

Instead of hard-switching models, a small gating MLP maps the causal context $Z_t$ to scale vector $\gamma(Z_t)$ and shift vector $\beta(Z_t)$:

```math
\gamma(Z_t), \beta(Z_t) = \text{MLP}_{\text{gate}}(Z_t)
```

The asset factor vector $X_{i, t}$ is modulated via element-wise affine transformation:

```math
\tilde{X}_{i, t} = \gamma(Z_t) \odot X_{i, t} + \beta(Z_t)
```

where:
- $\gamma(Z_t) \in \mathbb{R}^K$ scales the factor sensitivity (can amplify, mute, or invert factor sign).
- $\beta(Z_t) \in \mathbb{R}^K$ applies a regime-dependent baseline shift.
- The gating MLP parameters are shared across all assets $i=1, \dots, N$.

---

## Architectural Diagram

![FiLM Context Gating Architecture](../assets/film_gating.drawio.svg)

---

## References

1. **Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018).** *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI Conference on Artificial Intelligence (AAAI '18).
2. **Kelly, B., Pruitt, S., & Su, Y. (2019).** *Characteristics Are Covariances: A Unified Model of Risk and Return.* Journal of Financial Economics, 134(3), 501–524.
3. **Gu, S., Kelly, B., & Xiu, D. (2020).** *Empirical Asset Pricing via Machine Learning.* The Review of Financial Studies, 33(5), 2223–2273.
