# ADR-0001: Liquid ETF MVP Universe & Point-in-Time Equity Policy

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

Backtesting on survivor-biased single-equity universes produces artificially inflated momentum and value returns. Acquiring and cleaning point-in-time (PIT) equity constituent histories including delisted securities requires significant data engineering before validating the core modeling hypothesis.

## Decision

Start MVP development (`configs/dataset.yaml`) on 9 liquid broad-market and sector ETFs (`SPY, QQQ, IWM, XLF, XLE, XLK, TLT, GLD, EEM`) starting `2010-01-01`, with `fee_bps_liquid_etf: 8` + `slippage_bps: 2`. Defer single-equity expansion until PIT constituent histories (including delisted tickers) are available.

## Consequences

- **Positive:** Eliminates survivorship bias in Phase 1–4 model validation and keeps `batch_size: 1` cross-sections fast to iterate on.
- **Negative:** Small cross-section ($N = 9$) increases cross-sectional IC variance; requires multi-fold walk-forward aggregation and stress testing at `fee_bps_equity: 20` before scaling.
