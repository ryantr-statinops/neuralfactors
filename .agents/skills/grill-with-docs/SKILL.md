---
name: grill-with-docs
description: "Interactive design interview to resolve ambiguities before coding a new module or trade-off, capturing crystallized decisions into docs/plan/adr/ and domain terms."
metadata:
  source: adapted from mattpocock/skills (grill-with-docs + domain-modeling)
  group: design
---

# Grill With Docs

Use before implementing a complex module, changing a public contract, or making a hard-to-reverse architectural choice.

---

## 1. Relentless Design Interview

1. **Resolve One Branch at a Time:** Ask focused questions to surface hidden assumptions (edge cases, missing data, masking, numerical stability, computational cost, transaction cost assumptions).
2. **Explore the Codebase First:** Check `configs/*.yaml`, `docs/spec/`, and `docs/dev/contracts/` before asking the user questions that the repo already answers.
3. **Stress-Test Quantitative Invariants:**
   - How does this behave on warmup boundaries or missing tickers?
   - Is it strictly causal over `[t-W, t]`?
   - Does it preserve `purge_days >= horizon_days`?

---

## 2. Capture Decisions & Terms

- **ADRs (`docs/plan/adr/`):** Create a new numbered ADR (`000N_<slug>.md`) and update `docs/plan/adr/README.md` **only** when a decision is:
  1. Hard to reverse,
  2. Surprising without context, and
  3. The result of a real trade-off between viable alternatives.
- **Contracts (`docs/dev/contracts/`):** If the interview resolves a tensor shape, config key, or data schema boundary, update the corresponding contract doc cleanly before coding.
- **Domain Terminology:** Keep terminology consistent across code, YAML configs, and specs (e.g., `purge_days` vs `embargo_days`, `Rank IC` vs `Pearson IC`, `net-of-cost Sharpe`).
