# Module 05: Quant Traps & Validation

## Philosophy
Most high-performing financial ML results in literature are false positives caused by subtle bugs in evaluation. NeuralFactor enforces strict engineering defenses against them.

## Traps & Enforced Defenses

### 1. Data Leakage (Point-in-Time Discipline)
- **Trap:** Normalizing features across the entire historical series or using future values in rolling windows.
- **Defense:**
  - All feature scaling (z-score, min-max, ranking) is strictly computed cross-sectionally per timestamp $t$.
  - Any time-series scaling must fit strictly on rolling lookback windows $[t-W, t]$.

### 2. Overlapping Forward Labels
- **Trap:** When predicting $H$-day forward returns ($r_{t \to t+H}$), daily samples share $H-1$ days of identical market information. Standard K-fold or random splits cause extreme train-test leakage.
- **Defense:** Chronological Walk-Forward Validation with **Purging** and **Embargoing**:

```
Train Fold: [Day 1 ................. Day 100]
Purge Gap:                                  [101..105] (Dropped: label spans into test)
Test Fold:                                            [106 ....... Day 130]
Embargo:                                                                   [131..135] (Dropped: post-test autocorrelation buffer)
Next Train Fold:                                                                       [136 ...]
```

### 3. Misaligned Objective Functions
- **Trap:** Standard MSE regression optimizes for outliers (earnings surprises, black swan moves), destroying rank signal across ordinary assets.
- **Defense:** Direct optimization of differentiable rank / IC loss across the cross-section.

### 4. Turnover & Execution Cost Illusion
- **Trap:** Daily rebalancing strategies claiming Sharpe > 3.0 that fail when tested against 5–10 bps realistic execution costs.
- **Defense:** All evaluation metrics report **net-of-cost** performance with realistic fee/slippage schedules.
