# `poc` — Proof of Concept & Research Core

Layer 1: causal quantitative research, walk-forward ablation, net-of-cost backtesting, and artifact export. **Must never import from `application`.**

## Index

| Package | Purpose |
|---|---|
| `data/` | Canonical market/factor schema, adapters, loader, purged CV splitter, PyTorch dataset |
| `factors/` | Causal technical & liquidity factors, macro context $Z_t$, cross-sectional normalizer |
| `models/` | Baselines (`A0`, `A1`), `FiLMGenerator`, `CrossNetwork`, `NeuralFactorNet`, IC/Spearman losses |
| `evaluation/` | Training runner, `A0`–`A4` walk-forward ablation, 2nd-order Hessian discovery |
| `backtest/` | Cost- and turnover-penalized QP portfolio optimizer and net-of-cost metrics |
| `artifacts/` | Versioned bundle serialization (weights, config, normalizer, `model_version`) |
| `tracking/` | Optional MLflow experiment logger with `NullLogger` fallback |
| `viz/` | Data, training, interaction, and backtest tearsheet plots |
