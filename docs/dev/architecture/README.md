# Architecture (`docs/dev/architecture/`)

Internal software structure and data flow across `src/poc/` (Research Core) and `src/application/` (SDK, CLI, FastAPI).

| Document | Focus |
|---|---|
| [module_dependency_graph.md](module_dependency_graph.md) | Strict package import DAG and boundary rules |
| [training_and_backtest_flow.md](training_and_backtest_flow.md) | End-to-end PoC research flow from `configs/*.yaml` to backtest metrics |
| [application_serving_flow.md](application_serving_flow.md) | Downstream `application` flow across SDK (`AlphaEngine`), CLI, and FastAPI |
