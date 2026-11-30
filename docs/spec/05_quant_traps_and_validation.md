# Module 05: Quant Traps & Validation

## Empirical Realities in Financial Machine Learning

In quantitative finance, many published backtest findings and machine learning results fail to replicate out-of-sample or live in production. As highlighted extensively in literature (e.g. Marcos López de Prado's *Advances in Financial Machine Learning*, 2018; Campbell Harvey et al., *...and the Cross-Section of Expected Returns*, 2016), standard cross-validation techniques developed for independent and identically distributed (i.i.d.) computer vision or NLP benchmarks produce severe backtest overfitting when applied naively to financial time series.

NeuralFactor embeds strict algorithmic safeguards against four major categories of empirical errors.

---

## 1. Survivorship Bias & Universe Selection

### The Risk
Constructing an equity universe based on today's active index constituents (e.g. pulling historical data for the current 500 members of the S&P 500) systematically introduces survivorship bias. It excludes companies that went bankrupt, were acquired, or were delisted during the historical sample, heavily inflating historical factor performance.

### Safeguards
- **Point-in-Time Index Constituents:** If researching individual equities, historical universe membership must be reconstructed as it was known on each rebalance date, including delisting returns and terminal payouts.
- **Liquid ETF Universe Alternative (Phase 1 Baseline):** For initial research and development, NeuralFactor recommends starting with a universe of liquid broad-market and sector/asset-class ETFs (e.g. SPY, QQQ, IWM, XLF, XLE, XLK, TLT, GLD, EEM). ETFs trade continuously with high liquidity, minimal survivorship distortion, and reliable public historical records.

---

## 2. Point-in-Time Feature Alignment (Lookahead Bias)

### The Risk
Computing z-scores, quantile normalizations, or macroeconomic indicators across the entire multi-year dataset allows future distributional knowledge to leak backward into early historical training samples.

### Safeguards
- **Cross-Sectional Normalization:** All cross-asset ranking and standardization (mean zero, unit variance) must be evaluated exclusively across assets present at timestamp $t$:

```math
\tilde{x}_{i, t} = \frac{x_{i, t} - \mu_{X, t}}{\sigma_{X, t}}
```

- **Backward-Looking Time Windows:** Any time-series calculation (e.g. 21-day realized volatility, 12-month momentum) is computed strictly over the closed interval $[t-W, t]$.

---

## 3. Overlapping Forward Labels (Information Leakage)

### The Risk
When forecasting $H$-day forward returns ($r_{t \to t+H}$), daily samples share $H-1$ days of identical market price evolution. Standard K-fold or random cross-validation randomly shuffles observations, causing training samples to directly leak future ground-truth price movements into test folds.

### Safeguards
NeuralFactor implements **Purged and Embargoed Walk-Forward Validation**:

```
Train Fold: [Day 1 ................. Day 100]
Purge Gap:                                  [101..105] (Dropped: labels cross into test horizon)
Test Fold:                                            [106 ....... Day 130]
Embargo:                                                                   [131..135] (Dropped: autocorrelation buffer)
Next Train Fold:                                                                       [136 ...]
```

- **Purging:** Any training observation whose forward label horizon overlaps with the start of the test fold is discarded.
- **Embargoing:** A post-test buffer period (e.g. 5–10 trading days) is dropped before starting the subsequent training fold to prevent autoregressive memory leakage.

---

## 4. Turnover & Execution Cost Illusion

### The Risk
High daily rank churn generates enticing gross returns on paper that completely evaporate under realistic market frictions.

### Safeguards
- All evaluation tearsheets compute **net-of-cost performance** across conservative fee tiers:
  - Large-Cap / Liquid ETFs: 5–10 bps per side.
  - Mid-Cap / Individual Equities: 15–25 bps per side.
- Evaluation metrics track annualized turnover, breakeven transaction costs (the friction level where Sharpe drops to zero), and strategy capacity.
