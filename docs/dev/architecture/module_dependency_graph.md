# Module Dependency Graph

`src/neuralfactor/` is organized as a strict Directed Acyclic Graph (DAG). Lower layers must never import from higher layers.

```mermaid
flowchart TD
    CFG["configs/*.yaml"] --> DATA["neuralfactor.data"]
    CFG --> FACTORS["neuralfactor.factors"]
    CFG --> MODELS["neuralfactor.models"]
    CFG --> BACKTEST["neuralfactor.backtest"]

    DATA --> FACTORS
    DATA --> ENGINE["neuralfactor.engine"]
    FACTORS --> MODELS
    MODELS --> ENGINE
    MODELS --> ALPHA["neuralfactor.alpha"]
    DATA --> CORE["neuralfactor.core"]
    FACTORS --> CORE
    MODELS --> CORE
    ALPHA --> CORE
    ENGINE --> BACKTEST

    CORE --> CLI["cli.py / api/"]
    SCRIPTS["train.py / evaluate.py / backtest.py"] --> DATA
    SCRIPTS --> FACTORS
    SCRIPTS --> MODELS
    SCRIPTS --> ENGINE
    SCRIPTS --> BACKTEST
    SCRIPTS --> TRACKING["neuralfactor.tracking"]
    SCRIPTS --> VIZ["neuralfactor.viz"]
    CFG --> TRACKING
    CFG --> VIZ
```

---

## Layer Responsibilities & Import Rules

| Package | Allowed Imports (Internal) | Forbidden Imports | Responsibility |
|---|---|---|---|
| `neuralfactor.data` | None | `factors`, `models`, `alpha`, `core`, `engine`, `backtest`, `tracking`, `viz` | Schema (`schema.py`), adapters (`adapters/`), ingestion (`loader.py`), purged CV (`splitter.py`), PyTorch dataset (`dataset.py`) |
| `neuralfactor.factors` | `data` (utilities/types only) | `models`, `alpha`, `core`, `engine`, `backtest`, `tracking`, `viz` | Causal asset features (`technical.py`, `liquidity.py`), normalizer, and macro context (`context.py`) |
| `neuralfactor.models` | None (pure `torch.nn`) | `data`, `factors`, `alpha`, `core`, `engine`, `backtest`, `tracking`, `viz` | `dcn.py`, `film.py`, `net.py`, `losses.py`, `baselines.py` |
| `neuralfactor.alpha` | `models` (types/outputs) | `data`, `factors`, `core`, `engine`, `backtest`, `tracking`, `viz` | Cross-sectional ranking (`ranking.py`), OOS calibration (`confidence.py`), signal rules (`signals.py`) |
| `neuralfactor.core` | `data`, `factors`, `models`, `alpha` | `backtest`, `tracking`, `viz`, `api` | `AlphaEngine` SDK (`engine.py`) and artifact serialization (`serialization.py`) |
| `neuralfactor.engine` | `data`, `models`, `core` | `backtest`, `tracking`, `viz` | Research runners (`trainer.py`, `evaluator.py`) and 2nd-order attribution (`discovery.py`) |
| `neuralfactor.backtest` | `engine`, `alpha` | `models` (training internals), `tracking`, `viz` | Cost-penalized QP (`portfolio.py`) and net-of-cost reporting (`metrics.py`) |
| `neuralfactor.tracking` | None | `data`, `factors`, `models`, `alpha`, `core`, `engine`, `backtest` | `MLflowLogger` and `NullLogger` fallback (`mlflow_logger.py`) |
| `neuralfactor.viz` | None (pure `matplotlib`) | `data`, `factors`, `models`, `alpha`, `core`, `engine`, `backtest` | Stage figures (`data.py`, `training.py`, `interactions.py`, `backtest.py`) |
| `neuralfactor.api` | `core`, `alpha` | `backtest`, `tracking`, `viz` | Optional FastAPI serving layer (`POST /v1/alpha/predict`) |

---

## Boundary Rules

1. **No PyTorch Leakage in Data/Factors:** `loader.py`, `splitter.py`, `technical.py`, `liquidity.py`, and `context.py` operate on NumPy/pandas structures; tensor conversion happens in `data/dataset.py`.
2. **Pure Model Modules:** `neuralfactor.models` must remain agnostic to ticker symbols and file paths—taking only tensors and hyper-parameters.
3. **Decoupled Tracking & Visualization:** `neuralfactor.viz` accepts NumPy/pandas inputs and returns `matplotlib.figure.Figure` objects; `neuralfactor.tracking` remains optional via `NullLogger` (`ADR-0004`).
4. **Config Injection:** Root entrypoints (`train.py`, `evaluate.py`, `backtest.py`) parse YAML configs and inject parameters downward.
