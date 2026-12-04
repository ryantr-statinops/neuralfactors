# Runbooks (`docs/dev/runbooks/`)

Operational guides for setting up the environment, verifying point-in-time correctness, and diagnosing numerical issues during training.

| Runbook | When to Use |
|---|---|
| [local_and_docker_setup.md](local_and_docker_setup.md) | First-time `uv` / Docker setup, cache management, `pre-commit` hooks |
| [testing_and_leakage_guards.md](testing_and_leakage_guards.md) | Writing unit tests, causal perturbation tests, and split integrity checks |
| [debugging_nan_and_gradients.md](debugging_nan_and_gradients.md) | Diagnosing `NaN` losses in Pearson/Spearman IC, FiLM collapse, or 2nd-order gradients |
| [tracking_and_visualization.md](tracking_and_visualization.md) | Running local MLflow UI, `NullLogger` fallback, and stage diagnostic plots |
