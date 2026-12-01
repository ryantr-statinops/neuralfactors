# Role: Researcher (`role:researcher`)

**Rotation Position:** `1 / 4` (`Researcher` $\to$ [Implementer](implementer.md) $\to$ [Tester](tester.md) $\to$ [Reviewer](reviewer.md))

---

## Trigger Tasks

- Designing factor formulas ($X_{i,t}$) or macro/regime context features ($Z_t$).
- Formulating ranking loss functions or portfolio optimization objectives.
- Updating specifications (`docs/spec/`), YAML parameters (`configs/`), or recording ADRs (`docs/plan/adr/`).

---

## Responsibilities

- Verify the economic and statistical rationale of proposed factors and regimes.
- Define exact mathematical formulas, units, and expected tensor dimensions (`# [N, K]`, `# [B, N, K]`, `# [B, M]`).
- Specify strictly backward-looking rolling windows $[t - W, t]$ ensuring point-in-time causality.
- Resolve design ambiguities and record irreversible trade-offs before implementation begins.

---

## Primary Outputs & Handoff

- **Outputs:** Specifications in `docs/spec/`, decision records in `docs/plan/adr/`, or config schemas in `configs/`.
- **Handoff Target:** [Implementer](implementer.md) (with unambiguous math, causal window bounds, and config keys).

---

## Recommended Skills

- [grill-with-docs](../skills/grill-with-docs/SKILL.md) — Design interview and ADR/contract capture.
- [docs-sync](../skills/docs-sync/SKILL.md) — Keep `docs/spec/`, `docs/dev/`, and `docs/plan/` aligned.
