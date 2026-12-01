# Local & Docker Setup Runbook

Standardized commands for running NeuralFactor locally with `uv` or in containers via Docker.

---

## 1. Local Environment (`uv` — Recommended)

```bash
# Sync runtime + dev dependencies (creates .venv via hardlinks)
uv sync --extra dev

# Run tests, linter, and formatter
uv run pytest
uv run ruff check .
uv run black --check .

# Optional: install git pre-commit hooks
uv run pre-commit install
```

### Cache & Storage Notes
- `uv` stores downloaded wheels (including PyTorch/CUDA) in `~/.cache/uv` and hardlinks them into `.venv/`.
- Always invoke `uv run pytest` (not bare `pytest`) after `uv sync --extra dev` so the project `.venv` is used consistently.

---

## 2. Containerized Environment (Docker)

Services defined in `docker-compose.yml`:
- `dev`: Interactive development shell with repository mounted.
- `test`: Runs `pytest` in a clean container.
- `jupyter`: Starts JupyterLab for exploratory notebook work (`notebooks/`).

```bash
# Validate compose configuration
docker compose config

# Run automated test suite in container
docker compose run --rm test

# Open interactive shell
docker compose run --rm dev
```

---

## 3. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `uv run pytest` reinstalls packages slowly | `--extra dev` not yet synced or cache cold | Run `uv sync --extra dev` once; subsequent `uv run pytest` runs reuse `.venv` |
| `ruff` or `black` fails in CI | Line length > 100 or unsorted imports | Run `uv run ruff check . --fix && uv run black .` |
| Docker permission errors on mounted `data/` | UID mismatch inside container | Run with local user UID or clean untracked files in `data/` |
