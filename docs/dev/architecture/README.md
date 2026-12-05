# Architecture (`docs/dev/architecture/`)

Internal software structure and data flow across `src/poc/` (Research Core) and `src/application/` (SDK, CLI, FastAPI).

| Document | Focus |
|---|---|
| [module_dependency_graph.md](module_dependency_graph.md) | Strict package import DAG and boundary rules |
| [training_and_backtest_flow.md](training_and_backtest_flow.md) | End-to-end execution from `configs/*.yaml` to backtest metrics |
