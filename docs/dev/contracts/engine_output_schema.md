# AlphaEngine Interface & Output Schema Contract

Defines the public Python SDK contract for `AlphaEngine` and the standardized cross-sectional output schema consumed by downstream trading, screening, or API systems.

---

## 1. Python SDK Contract (`application.sdk.AlphaEngine`)

```python
from application.sdk import AlphaEngine

engine = AlphaEngine.from_pretrained("artifacts/neuralfactor-etf-v1")
result = engine.predict(data=market_data, factors=factor_data, context=macro_context)
```

### Methods
- `AlphaEngine.from_pretrained(artifact_path: str | Path, device: str = "auto") -> AlphaEngine`
  - Loads serialized model weights, frozen `model.yaml` / `factors.yaml` metadata, normalizer parameters, and `model_version`.
- `AlphaEngine.predict(data, factors=None, context=None, as_of=None) -> AlphaPredictionBatch`
  - Accepts standardized DataFrames or adapter inputs, enforces causal window validation (no future timestamps beyond `as_of`), and runs inference in `torch.no_grad()` mode.

---

## 2. Standardized Output Schema (`AlphaPredictionRecord`)

Each `(timestamp, symbol)` prediction row exposes strictly separated fields:

| Field | Type | Description |
|---|---|---|
| `symbol` | `str` | Asset ticker identifier |
| `timestamp` | `str` (ISO-8601 date) | Point-in-time evaluation timestamp $t$ |
| `alpha_score` | `float` | Predicted cross-sectional return/rank score $\hat{r}_{i,t+H}$ |
| `rank` | `int` | 1-based cross-sectional rank at timestamp $t$ (`1` = highest `alpha_score`) |
| `percentile` | `float` | Cross-sectional percentile in `[0.0, 1.0]` at timestamp $t$ |
| `signal` | `Literal["LONG", "SHORT", "NEUTRAL"]` | Discrete directional signal derived from `alpha_score` / `percentile` thresholds |
| `confidence` | `float` | Calibrated prediction confidence in `[0.0, 1.0]` (never raw uncalibrated logits) |
| `model_version` | `str` | Immutable artifact identifier / version tag |

---

## 3. Separation Invariants

1. **Score vs. Confidence:** `confidence` must be estimated via OOS calibration or dispersion/stability metrics (`poc/artifacts/confidence.py`, re-exported via `application/sdk/confidence.py`), not copied directly from `alpha_score`.
2. **Score vs. Signal:** `signal` is a thresholded transformation (`application/sdk/signals.py`) governed by config rules (`top_quantile`, `bottom_quantile`, `min_confidence`).
3. **Downstream Responsibility:** `AlphaEngine` does not execute orders, size capital, or manage broker state. Portfolio weights and execution belong to `poc/backtest/portfolio.py` or downstream OMS systems.
