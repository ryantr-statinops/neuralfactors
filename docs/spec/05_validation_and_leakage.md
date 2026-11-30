# Module 05: Validation & Leakage Safeguards

## Objective
Establish strict algorithmic defenses against data leakage, overlapping labels, survivorship bias, and transaction cost distortions in backtesting.

---

## 1. Purged & Embargoed Cross-Validation

### Problem
When predicting $H$-day forward returns ($r_{t \to t+H}$), successive daily observations share $H-1$ days of identical market price evolution. Standard K-fold or random train/test splits cause training samples to directly leak future price moves into test folds.

### Safeguard
NeuralFactor uses Purged and Embargoed Walk-Forward Validation:

![Purged and Embargoed Validation Timeline](../assets/purged_walk_forward.drawio.svg)

1. **Purging:** Any training observation whose forward prediction window overlaps with the start of the test split is discarded:
   
```math
\text{Purge Window} = [t_{\text{test\_start}} - H, \, t_{\text{test\_start}}]
```

2. **Embargoing:** An additional buffer period (5–10 trading days) is dropped immediately after the test fold before starting subsequent training folds to eliminate autoregressive serial correlation.

---

## 2. Point-in-Time Feature Alignment

### Problem
Standardizing features using mean and variance computed over the entire historical dataset leaks future distributional properties backward into historical samples.

### Safeguard
- **Cross-Sectional Standardization:** Asset features are normalized exclusively across assets present at timestamp $t$:

```math
\tilde{x}_{i, t} = \frac{x_{i, t} - \mu_{X, t}}{\sigma_{X, t}}
```

- **Causal Lookback Windows:** Any time-series metric (e.g. 21-day realized volatility, 12-month momentum) is calculated strictly over the closed backward interval $[t-W, t]$.

---

## 3. Survivorship Bias Mitigation

### Problem
Evaluating factor strategies exclusively on today's active index constituents (e.g., current S&P 500 members) excludes companies that went bankrupt, merged, or were delisted, artificially inflating historical strategy performance.

### Safeguard
- **Baseline Universe (Phase 1):** Research begins with a liquid ETF universe (e.g. SPY, QQQ, IWM, XLF, XLE, XLK, TLT, GLD, EEM). ETFs trade continuously with high liquidity, eliminate delisting distortions, and provide reliable public price histories.
- **Single-Stock Universe (Phase 2):** When scaling to individual equities, historical constituent membership must be reconstructed point-in-time on each historical rebalance date, incorporating delisting returns.

---

## 4. Net-of-Cost Evaluation

### Problem
Strategies that trade high-turnover signals can show attractive gross returns that turn negative once realistic execution costs are deducted.

### Safeguard
All backtest reports must report performance net of trading fees:
- Liquid ETF universe: 5–10 bps per side.
- Individual equity universe: 15–25 bps per side.
- Metrics must track monthly turnover and the breakeven cost limit where net Sharpe falls to zero.
