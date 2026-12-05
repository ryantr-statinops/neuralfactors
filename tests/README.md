# `tests` — Test Suite Architecture

Structured by testing scope and architectural layer.

## Index

| Directory | Scope | Purpose |
|---|---|---|
| `unit/` | `poc/{data,factors,models}` | Fast isolated unit tests (schemas, factors, tensor shapes, gradcheck) |
| `invariants/` | Quant guarantees | Purged/embargoed CV gaps, portfolio dollar-neutrality & limits, no-lookahead |
| `poc/` | Layer 1 E2E | Interaction discovery, net-of-cost metrics, `A0`–`A4` ablation, tracking, viz |
| `integration/` | Cross-layer contracts | Config validation, `poc` $\leftrightarrow$ `application` boundary guards, artifact roundtrip |
| `application/` | Layer 2 | `sdk/` (ranking, confidence, signals, `AlphaEngine`), `cli/`, and `api/` |
