# ADR-0002: Purged & Embargoed Walk-Forward Validation

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

Forward return labels ($y_{i,t}$ with `horizon_days: 5`) span overlapping multi-day intervals $[t, t+H]$. Standard K-fold CV or random shuffling leaks future return realizations and regime autocorrelation from validation/test windows into training.

## Decision

Enforce `scheme: purged_walk_forward` in `configs/dataset.yaml` via `PurgedGroupTimeSeriesSplit` with `train_days: 756`, `test_days: 126`, `purge_days: 5` (`>= horizon_days`), and `embargo_days: 10`.

## Consequences

- **Positive:** Guarantees temporal separation between training labels and out-of-sample evaluation windows.
- **Negative:** Reduces effective sample count by `purge_days + embargo_days` per fold boundary; `splitter.py` must reject invalid configurations where `purge_days < horizon_days`.
