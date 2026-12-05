# `src` — Source Architecture

Two-layer package separation with strict one-way dependency (`application -> poc`).

## Index

| Package | Layer | Purpose |
|---|---|---|
| `poc/` | Layer 1 (Research Core) | Causal data/factors, models, evaluation, backtest, artifacts, tracking, viz |
| `application/` | Layer 2 (Applications) | `AlphaEngine` SDK, CLI, and optional FastAPI serving built on `poc` |
