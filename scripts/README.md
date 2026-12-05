# Operational & Research Scripts (`scripts/`)

Thin orchestration runners built on top of `src/poc/` and `src/application/`. Business logic stays in `src/`; scripts read `configs/*.yaml`, execute workflows, and write outputs to gitignored `data/` and `experiments/`.

## Directory Structure

```text
scripts/
├── README.md
├── data/
│   ├── fetch_market_data.py      # Download 9 ETFs (Yahoo Finance) + T10Y2Y (FRED)
│   └── validate_dataset.py       # Verify OHLCV coverage, warmup, and factor correlations
├── experiments/
│   ├── run_m4_ablation.py        # Run A0-A4 walk-forward ablation (0/10/22 bps) + MLflow
│   └── export_tearsheets.py      # Export Stage 1 & M4 diagnostic PNG figures
└── ops/
    └── serve_api.py              # Launch FastAPI endpoint from a saved artifact bundle
```

## Quick Commands

```bash
# 1. Fetch real ETF OHLCV + FRED T10Y2Y spread into data/raw/ & data/context/
uv run python scripts/data/fetch_market_data.py

# 2. Validate dataset & 21-factor pipeline readiness
uv run python scripts/data/validate_dataset.py --market-data data/raw --context-data data/context/yield_spread.parquet

# 3. Run M4.4 walk-forward ablation across A0-A4
uv run python scripts/experiments/run_m4_ablation.py --market-data data/raw --context-data data/context/yield_spread.parquet

# 4. Export diagnostic tearsheet figures
uv run python scripts/experiments/export_tearsheets.py --ablation-csv experiments/m4_ablation.csv --market-data data/raw

# 5. Serve trained AlphaEngine bundle via FastAPI
uv run python scripts/ops/serve_api.py --artifact-dir checkpoints/dcn_film --port 8000
```
