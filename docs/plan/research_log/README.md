# Research Log (`docs/plan/research_log/`)

Lightweight markdown summaries of out-of-sample experiments and ablation runs.

---

## Artifact Hygiene Rules

1. **Markdown Summaries Only:** Store concise tables, config references, and conclusions here.
2. **Never Commit Raw Outputs:** `.parquet`, `.csv`, `.pth`, `.pt`, checkpoints, and large raw plots are gitignored (`data/`, `checkpoints/`, `experiments/`) and must not be committed.
3. **Reproducibility Metadata:** Every entry created from [template_experiment.md](template_experiment.md) must record the exact Git commit SHA, YAML config changes, and transaction cost tier (`0`, `10`, or `22` bps).

---

## Entries

- [0001_synthetic_ablation_benchmark.md](0001_synthetic_ablation_benchmark.md) — Synthetic panel sanity benchmark (`A0`–`A4`).
- [0002_real_market_ablation_15ep.md](0002_real_market_ablation_15ep.md) — Real-market 9-ETF purged walk-forward ablation (`A0`–`A4`, `--epochs 15`, MLflow run `e12cb424`).
