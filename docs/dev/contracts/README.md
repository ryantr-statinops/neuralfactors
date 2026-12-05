# Contracts (`docs/dev/contracts/`)

Strict interface definitions between data pipelines, YAML configurations, and PyTorch model layers.

| Document | Scope |
|---|---|
| [data_schema.md](data_schema.md) | Market data, factor panels, macro context, and label schemas |
| [factor_catalog.md](factor_catalog.md) | Canonical factor definitions, causal $[t-W, t]$ formulas, and quant citations |
| [config_schema.md](config_schema.md) | Key-by-key reference for `configs/*.yaml` |
| [model_io_and_tensors.md](model_io_and_tensors.md) | Tensor shapes, masking conventions, dtypes, and gradient requirements |
| [engine_output_schema.md](engine_output_schema.md) | `AlphaEngine` SDK interface and standardized `alpha_score` / `rank` / `signal` / `confidence` schema |
