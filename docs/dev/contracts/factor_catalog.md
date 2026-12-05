# Factor Catalog & Quant Citations

Canonical reference for all asset-level factors ($X_{i,t}$) and macro/regime context variables ($Z_t$) implemented in `src/poc/factors/`. Every factor is **strictly causal** over the backward-looking window $[t-W, t]$.

---

## 1. Asset-Level Factors ($X_{i,t}$) — 21 OHLCV & Cross-Asset Signals

### 1.1 Momentum & Trend (`src/poc/factors/technical.py`)

| Factor | Window | Formula / Definition | Reference |
|---|---|---|---|
| `momentum_12_1` | $W=252, \text{skip}=21$ | $\log(P_{i,t-21} / P_{i,t-252})$ | Jegadeesh & Titman (1993) |
| `momentum_3m` | $W=63$ | $\log(P_{i,t} / P_{i,t-63})$ | Gu, Kelly & Xiu (2020) |
| `momentum_1m` | $W=21$ | $\log(P_{i,t} / P_{i,t-21})$ | Gu, Kelly & Xiu (2020) |
| `reversal_5` | $W=5$ | $-\log(P_{i,t} / P_{i,t-5})$ | Jegadeesh (1990); Gu, Kelly & Xiu (2020) |
| `dist_high_252` | $W=252$ | $P_{i,t} / \max_{s \in [t-251, t]} H_{i,s} - 1$ | George & Hwang (2004); Qlib Alpha158 |
| `ma_ratio_21` | $W=21$ | $P_{i,t} / \text{MA}_{21}(P_{i,t}) - 1$ | Qlib Alpha158 |

### 1.2 Candlestick Microstructure (`src/poc/factors/technical.py`)

Derived from daily adjusted/unadjusted OHLC bars (`open`, `high`, `low`, `close`):

| Factor | Window | Formula / Definition | Reference |
|---|---|---|---|
| `intraday_ret` | $1\text{d}$ | $(C_{i,t} - O_{i,t}) / O_{i,t}$ | Qlib Alpha158 (`KMID`) |
| `klen` | $1\text{d}$ | $(H_{i,t} - L_{i,t}) / O_{i,t}$ | Qlib Alpha158 (`KLEN`) |
| `close_pos` | $1\text{d}$ | $(C_{i,t} - L_{i,t}) / (H_{i,t} - L_{i,t})$ | Kakushadze (2016) (`Alpha #101` family) |

### 1.3 Volatility & Tail Risk (`src/poc/factors/volatility.py` & `technical.py`)

| Factor | Window | Formula / Definition | Reference |
|---|---|---|---|
| `realized_vol_21` | $W=21$ | $\sqrt{252} \cdot \text{std}_{[t-20, t]}(r_{i,s})$ | Gu, Kelly & Xiu (2020) |
| `garman_klass_vol_21` | $W=21$ | Range-based OHLC volatility estimator (annualized) | Garman & Klass (1980) |
| `downside_vol_21` | $W=21$ | $\sqrt{252} \cdot \sqrt{\frac{1}{W}\sum_{s=t-20}^{t} \min(r_{i,s}, 0)^2}$ | Sortino & van der Meer (1991) |
| `skew_21` | $W=21$ | Sample skewness of daily log returns over $[t-20, t]$ | Amaya et al. (2015) |
| `max_drawdown_63` | $W=63$ | $\min_{s \in [t-62, t]} \left(P_{i,s} / \max_{u \le s} P_{i,u} - 1\right)$ | Tail-risk / drawdown descriptor |

Garman-Klass daily variance estimator:

```math
\hat{\sigma}_{GK, t}^2 = \frac{1}{2}\left(\log\frac{H_t}{L_t}\right)^2 - (2\log 2 - 1)\left(\log\frac{C_t}{O_t}\right)^2
```

### 1.4 Liquidity & Price-Volume (`src/poc/factors/liquidity.py`)

| Factor | Window | Formula / Definition | Reference |
|---|---|---|---|
| `amihud_21` | $W=21$ | $\text{mean}_{[t-20, t]}\left(\frac{|R_{i,s}|}{\text{close}_{i,s} \cdot V_{i,s}} \cdot 10^6\right)$ | Amihud (2002) |
| `turnover_21` | $W=21$ | $V_{i,t} / \text{mean}_{[t-20, t]}(V_{i,s})$ | Gu, Kelly & Xiu (2020) |
| `pv_corr_21` | $W=21$ | $\text{corr}_{[t-20, t]}(r_{i,s}, \log(1 + V_{i,s}))$ | Kakushadze (2016); Qlib Alpha158 |
| `volume_vol_21` | $W=21$ | $\text{std}_{[t-20, t]}(V_{i,s}) / \text{mean}_{[t-20, t]}(V_{i,s})$ | Chordia et al. (2001) |

### 1.5 Cross-Asset Risk Sensitivities (`src/poc/factors/cross_asset.py`)

| Factor | Window | Formula / Definition | Reference |
|---|---|---|---|
| `beta_spy_63` | $W=63$ | $\text{Cov}_{[t-62, t]}(r_i, r_{\text{SPY}}) / \text{Var}_{[t-62, t]}(r_{\text{SPY}})$ | Fama & French (1992); Barra |
| `idio_vol_63` | $W=63$ | $\sqrt{252} \cdot \text{std}_{[t-62, t]}(r_i - \beta_{i,t} r_{\text{SPY}})$ | Ang et al. (2006); Gu, Kelly & Xiu (2020) |
| `corr_tlt_63` | $W=63$ | $\text{corr}_{[t-62, t]}(r_i, r_{\text{TLT}})$ | Cross-asset rate/safe-haven sensitivity |

---

## 2. Macro & Regime Context ($Z_t$) (`src/poc/factors/context.py`)

All $Z_t$ series are standardized via causal rolling z-score (`window = 252`):

| Context Variable | Window | Definition | Reference |
|---|---|---|---|
| `realized_vol_regime` | $21\text{d} / 252\text{d}$ | Causal z-score of equal-weighted market volatility | AQR Regime / FiLM conditioning |
| `yield_curve_slope` | $252\text{d}$ | Causal z-score of forward-filled Treasury spread (0.0 if omitted) | Estrella & Mishkin (1998) |
| `liquidity_stress` | $21\text{d} / 252\text{d}$ | Causal z-score of cross-sectional mean `amihud_21` | Amihud (2002) |
| `cross_sectional_dispersion` | $252\text{d}$ | Causal z-score of daily cross-sectional return std | Stivers & Sun (2010) |
| `equity_bond_corr` | $63\text{d} / 252\text{d}$ | Causal z-score of rolling correlation $\text{corr}(r_{\text{SPY}}, r_{\text{TLT}})$ | Baele et al. (2010) |

---

## 3. Scope Boundary: Why Fundamental Factors Are Deferred

Institutional equity taxonomies (**MSCI Barra**, **AQR Style Investing**) also include **Value** (`B/P`, `E/P`), **Quality** (`ROE`, `Gross Profitability`, `Accruals`), and **Size** (`log(ME)`). Because NeuralFactor's PoC universe (`configs/dataset.yaml`) targets **9 liquid ETFs** with daily OHLCV data, fundamental accounting descriptors are intentionally deferred until an equity universe with point-in-time (`PIT`) financial statements is introduced (see [ADR-0001](../../plan/adr/0001_etf_mvp_and_pit_policy.md) and [ADR-0007](../../plan/adr/0007_expanded_ohlcv_factor_library.md)).

---

## 4. References

1. **Gu, S., Kelly, B., & Xiu, D. (2020).** *Empirical Asset Pricing via Machine Learning.* The Review of Financial Studies, 33(5), 2223–2273.
2. **Kakushadze, Z. (2016).** *101 Formulaic Alphas.* Wilmott, 2016(84), 72–81.
3. **Yang, X., Liu, W., Zhou, D., Bian, J., & Liu, T.-Y. (2020).** *Qlib: An AI-oriented Quantitative Investment Platform* (Alpha158 / Alpha360 feature libraries). Microsoft Research.
4. **Jegadeesh, N., & Titman, S. (1993).** *Returns to Buying Winners and Selling Losers.* Journal of Finance, 48(1), 65–91.
5. **Amihud, Y. (2002).** *Illiquidity and stock returns: cross-section and time-series effects.* Journal of Financial Markets, 5(1), 31–56.
6. **Garman, M. B., & Klass, M. J. (1980).** *On the Estimation of Security Price Volatilities from Historical Data.* Journal of Business, 53(1), 67–78.
7. **Ang, A., Hodrick, R. J., Xing, Y., & Zhang, X. (2006).** *The Cross-Section of Volatility and Expected Returns.* Journal of Finance, 61(1), 259–299.
8. **MSCI Barra & AQR Capital Management.** *Global Equity Risk Model Style Descriptors & Systematic Factor Investing Literature.*
