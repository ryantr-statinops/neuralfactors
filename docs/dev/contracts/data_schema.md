# Data Schema Contract

All tabular datasets in `data/raw/`, `data/processed/`, and `data/context/` follow consistent indexing, typing, and point-in-time alignment rules.

---

## 1. Raw Market Data (`data/raw/`)

- **Index:** `pd.MultiIndex` named `["date", "ticker"]`, sorted ascending (`date` as timezone-naive `datetime64[ns]` trading dates, `ticker` as `str`).
- **Required Columns:**

| Column | Dtype | Notes |
|---|---|---|
| `open` | `float64` | Split/dividend adjusted or raw consistently |
| `high` | `float64` | Daily high |
| `low` | `float64` | Daily low |
| `close` | `float64` | Raw close |
| `adj_close` | `float64` | Default `price_field` in `configs/dataset.yaml` |
| `volume` | `float64` | Share/unit volume (non-negative) |

---

## 2. Asset Factor Panel $X_{i,t}$ (`data/processed/`)

- **Index:** `pd.MultiIndex` `["date", "ticker"]`.
- **Columns:** Must match keys under `asset_factors` in `configs/factors.yaml`:
  - `momentum_12_1`
  - `momentum_3m`
  - `realized_vol_21`
  - `reversal_5`
  - `amihud_21`
  - `turnover_21`
- **Normalization Rule:** Cross-sectional z-score computed **strictly within each `date`**, clipped to `[-clip_sigma, +clip_sigma]` (`3.0`).
- **Warmup Rows:** Initial rows lacking full lookback window (`252 + 21` days for `momentum_12_1`) are dropped or masked; never backfilled from future dates.

---

## 3. Macro Context $Z_t$ (`data/context/`)

- **Index:** `pd.DatetimeIndex` named `"date"`, aligned to trading calendar.
- **Columns:** Must match keys under `context_factors` in `configs/factors.yaml`:
  - `realized_vol_regime`
  - `yield_curve_slope`
  - `liquidity_stress`
- **Causality Rule:** Every value at `date = t` uses only observations `<= t`. External macro releases (e.g., treasury yields) must respect publication lag if applicable.

---

## 4. Forward Return Labels $y_{i,t}$

- **Definition:** For `horizon_days: H` (`5`) and `return_type: log`:

```math
y_{i,t} = \ln\left(\frac{P_{i, t+H}}{P_{i, t}}\right)
```

- **Purge Requirement:** Because $y_{i,t}$ spans $[t, t+H]$, training samples with $t + H > t_{\text{test\_start}}$ must be purged (`purge_days >= horizon_days`).
