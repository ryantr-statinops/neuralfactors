# Module Dependency Graph

`src/` is split into two strictly separated top-level packages following a Directed Acyclic Graph (DAG):
1. **`poc/` (Layer 1 — Proof of Concept & Research Core):** Independent quantitative research, model training, walk-forward validation, interaction discovery, backtesting, and artifact export. **Must never import from `application`.**
2. **`application/` (Layer 2 — Applications):** Consumer products built on top of `poc` (`sdk`, `cli`, `api`).

```mermaid
flowchart TD
    subgraph L1["Layer 1: poc (Proof of Concept & Research Core)"]
        CFG["configs/*.yaml"] --> DATA["poc.data"]
        CFG --> FACTORS["poc.factors"]
        CFG --> MODELS["poc.models"]
        CFG --> BACKTEST["poc.backtest"]

        DATA --> FACTORS
        DATA --> EVAL["poc.evaluation"]
        FACTORS --> MODELS
        MODELS --> EVAL
        DATA --> ARTIFACTS["poc.artifacts"]
        FACTORS --> ARTIFACTS
        MODELS --> ARTIFACTS
        EVAL --> BACKTEST
        CFG --> TRACKING["poc.tracking"]
        CFG --> VIZ["poc.viz"]
    end

    subgraph L2["Layer 2: application (Consumer Applications)"]
        SDK["application.sdk (AlphaEngine, ranking, confidence, signals)"]
        CLI["application.cli"]
        API["application.api"]

        SDK --> CLI
        SDK --> API
    end

    DATA --> SDK
    FACTORS --> SDK
    MODELS --> SDK
    ARTIFACTS --> SDK
    EVAL --> CLI
    BACKTEST --> CLI
```

---

## Layer Responsibilities & Import Rules

| Package | Allowed Imports (Internal) | Forbidden Imports | Responsibility |
|---|---|---|---|
| `poc.data` | None | `poc.factors`, `poc.models`, `poc.evaluation`, `poc.backtest`, `poc.artifacts`, `application.*` | Schema (`schema.py`), adapters (`adapters/`), ingestion (`loader.py`), purged CV (`splitter.py`), PyTorch dataset (`dataset.py`) |
| `poc.factors` | `poc.data` (utilities/types only) | `poc.models`, `poc.evaluation`, `poc.backtest`, `poc.artifacts`, `application.*` | Causal asset features (`technical.py`, `liquidity.py`), normalizer, and macro context (`context.py`) |
| `poc.models` | None (pure `torch.nn`) | `poc.data`, `poc.factors`, `poc.evaluation`, `poc.backtest`, `application.*` | `dcn.py`, `film.py`, `net.py`, `losses.py`, `baselines.py` |
| `poc.evaluation` | `poc.data`, `poc.factors`, `poc.models`, `poc.artifacts` | `application.*` | Research runners (`trainer.py`, `evaluator.py`) and 2nd-order attribution (`discovery.py`) |
| `poc.backtest` | `poc.evaluation` | `poc.models` (training internals), `application.*` | Cost-penalized QP (`portfolio.py`) and net-of-cost reporting (`metrics.py`) |
| `poc.artifacts` | `poc.data`, `poc.factors`, `poc.models` | `poc.backtest`, `application.*` | Versioned model + config + normalizer bundle serialization (`serialization.py`) |
| `poc.tracking` | None | `poc.data`, `poc.factors`, `poc.models`, `poc.evaluation`, `poc.backtest`, `application.*` | `MLflowLogger` and `NullLogger` fallback (`mlflow_logger.py`) |
| `poc.viz` | None (pure `matplotlib`) | `poc.data`, `poc.factors`, `poc.models`, `poc.evaluation`, `poc.backtest`, `application.*` | Stage figures (`data.py`, `training.py`, `interactions.py`, `backtest.py`) |
| `application.sdk` | `poc.data`, `poc.factors`, `poc.models`, `poc.artifacts` | `poc.backtest`, `poc.tracking`, `poc.viz`, `application.api`, `application.cli` | `AlphaEngine` SDK (`engine.py`), ranking, OOS calibration (`confidence.py`), signal rules (`signals.py`) |
| `application.cli` | `application.sdk`, `poc.*` | `application.api` | Unified CLI (`train`, `evaluate`, `predict`, `report`) |
| `application.api` | `application.sdk` | `poc.backtest`, `poc.tracking`, `poc.viz` | Optional FastAPI serving layer (`POST /v1/alpha/predict`) |

---

## Boundary Rules

1. **Strict Two-Layer Isolation:** `poc` must never import `application`. Guarded by `tests/integration/test_architecture_boundaries.py`.
2. **No PyTorch Leakage in Data/Factors:** `loader.py`, `splitter.py`, `technical.py`, `liquidity.py`, and `context.py` operate on NumPy/pandas structures; tensor conversion happens in `poc/data/dataset.py`.
3. **Pure Model Modules:** `poc.models` must remain agnostic to ticker symbols and file paths—taking only tensors and hyper-parameters.
4. **Decoupled Tracking & Visualization:** `poc.viz` accepts NumPy/pandas inputs and returns `matplotlib.figure.Figure` objects; `poc.tracking` remains optional via `NullLogger` (`ADR-0004`).
