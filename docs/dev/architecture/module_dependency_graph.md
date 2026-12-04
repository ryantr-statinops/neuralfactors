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
    ENGINE --> BACKTEST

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
| `neuralfactor.data` | None | `factors`, `models`, `engine`, `backtest`, `tracking`, `viz` | Ingestion (`loader.py`), purged/embargoed CV (`splitter.py`), PyTorch dataset (`dataset.py`) |
| `neuralfactor.factors` | `data` (utilities/types only) | `models`, `engine`, `backtest`, `tracking`, `viz` | Causal asset features (`technical.py`, `liquidity.py`) and macro context (`context.py`) |
| `neuralfactor.models` | None (pure `torch.nn`) | `data`, `factors`, `engine`, `backtest`, `tracking`, `viz` | `dcn.py`, `film.py`, `net.py`, `losses.py` |
| `neuralfactor.engine` | `data`, `models` | `backtest`, `tracking`, `viz` | Cross-sectional inference (`ranking.py`) and 2nd-order attribution (`discovery.py`) |
| `neuralfactor.backtest` | `engine` (types/outputs) | `models` (training internals), `tracking`, `viz` | Cost-penalized QP (`portfolio.py`) and net-of-cost reporting (`metrics.py`) |
| `neuralfactor.tracking` | None | `data`, `factors`, `models`, `engine`, `backtest` | `MLflowLogger` and `NullLogger` fallback (`mlflow_logger.py`) |
| `neuralfactor.viz` | None (pure `matplotlib`) | `data`, `factors`, `models`, `engine`, `backtest` | Stage figures (`data.py`, `training.py`, `interactions.py`, `backtest.py`) |

---

## Boundary Rules

1. **No PyTorch Leakage in Data/Factors:** `loader.py`, `splitter.py`, `technical.py`, `liquidity.py`, and `context.py` operate on NumPy/pandas structures; tensor conversion happens in `data/dataset.py`.
2. **Pure Model Modules:** `neuralfactor.models` must remain agnostic to ticker symbols and file paths—taking only tensors and hyper-parameters.
3. **Decoupled Tracking & Visualization:** `neuralfactor.viz` accepts NumPy/pandas inputs and returns `matplotlib.figure.Figure` objects; `neuralfactor.tracking` remains optional via `NullLogger` (`ADR-0004`).
4. **Config Injection:** Root entrypoints (`train.py`, `evaluate.py`, `backtest.py`) parse YAML configs and inject parameters downward.
