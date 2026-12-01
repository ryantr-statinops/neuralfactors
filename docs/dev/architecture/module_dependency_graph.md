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
```

---

## Layer Responsibilities & Import Rules

| Package | Allowed Imports (Internal) | Forbidden Imports | Responsibility |
|---|---|---|---|
| `neuralfactor.data` | None | `factors`, `models`, `engine`, `backtest` | Ingestion (`loader.py`), purged/embargoed CV (`splitter.py`), PyTorch dataset (`dataset.py`) |
| `neuralfactor.factors` | `data` (utilities/types only) | `models`, `engine`, `backtest` | Causal asset features (`technical.py`, `liquidity.py`) and macro context (`context.py`) |
| `neuralfactor.models` | None (pure `torch.nn`) | `data`, `factors`, `engine`, `backtest` | `dcn.py`, `film.py`, `net.py`, `losses.py` |
| `neuralfactor.engine` | `data`, `models` | `backtest` | Cross-sectional inference (`ranking.py`) and 2nd-order attribution (`discovery.py`) |
| `neuralfactor.backtest` | `engine` (types/outputs) | `models` (training internals) | Cost-penalized QP (`portfolio.py`) and net-of-cost reporting (`metrics.py`) |

---

## Boundary Rules

1. **No PyTorch Leakage in Data/Factors:** `loader.py`, `splitter.py`, `technical.py`, `liquidity.py`, and `context.py` operate on NumPy/pandas structures; tensor conversion happens in `data/dataset.py`.
2. **Pure Model Modules:** `neuralfactor.models` must remain agnostic to ticker symbols and file paths—taking only tensors and hyper-parameters.
3. **Config Injection:** Root entrypoints (`train.py`, `evaluate.py`, `backtest.py`) parse YAML configs and inject parameters downward.
