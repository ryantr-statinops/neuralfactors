# `application` — Application Layer

Layer 2: downstream product interfaces built on top of `poc`.

## Index

| Package | Purpose |
|---|---|
| `sdk/` | `AlphaEngine` inference SDK (`from_pretrained`, `predict`), ranking, confidence, signals |
| `cli/` | Unified `neuralfactor` CLI (`train`, `evaluate`, `predict`, `report`) |
| `api/` | Optional FastAPI service (`GET /health`, `POST /v1/alpha/predict`) |
