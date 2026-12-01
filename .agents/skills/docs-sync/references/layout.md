# NeuralFactor `docs/` Layout

```text
docs/
├── README.md        # Top-level map across spec/, dev/, and plan/
├── assets/          # .drawio.svg architecture and pipeline diagrams
├── spec/            # Mathematical specs, module I/O, validation discipline (01..06)
├── dev/             # Developer guide: architecture/, contracts/, runbooks/
└── plan/            # Execution plan: roadmap, experiment_matrix, milestones/, adr/, research_log/
```

## Placement Rules

- **Mathematical formulations & invariants** -> `docs/spec/`
- **Data schemas, tensor shapes (`[B, N, K]`), YAML key mappings, package DAG** -> `docs/dev/contracts/` & `docs/dev/architecture/`
- **Setup, leakage test patterns, NaN/gradient debugging** -> `docs/dev/runbooks/`
- **Task checklists, Go/No-Go gates, ADRs, OOS experiment summaries** -> `docs/plan/`

Every subdirectory under `docs/` maintains a `README.md` index listing its files.
