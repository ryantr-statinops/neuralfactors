# Research Log (`docs/plan/research_log/`)

Lightweight markdown summaries of out-of-sample experiments and ablation runs.

---

## Artifact Hygiene Rules

1. **Markdown Summaries Only:** Store concise tables, config references, and conclusions here.
2. **Never Commit Raw Outputs:** `.parquet`, `.csv`, `.pth`, `.pt`, checkpoints, and large raw plots are gitignored (`data/`, `checkpoints/`, `experiments/`) and must not be committed.
3. **Reproducibility Metadata:** Every entry created from [template_experiment.md](template_experiment.md) must record the exact Git commit SHA, YAML config changes, and transaction cost tier (`0`, `10`, or `22` bps).
