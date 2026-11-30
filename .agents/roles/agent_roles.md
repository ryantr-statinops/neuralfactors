# Agent Roles & Responsibilities

When working in this repository, agents operate under four functional roles:

---

## 1. Quantitative Researcher (`quant-researcher`)
- **Primary Responsibility:** Design and specify factor formulas, interaction layers, and regime features.
- **Key Deliverables:** Mathematical formulations, factor definitions in `configs/factors.yaml`, and empirical validation hypotheses.
- **Constraints:** Must verify point-in-time causality and theoretical grounding before proposing new features.

---

## 2. Machine Learning Engineer (`ml-engineer`)
- **Primary Responsibility:** Implement PyTorch neural network modules, custom ranking loss functions, and data loaders.
- **Key Deliverables:** Code in `src/neuralfactor/models/` (`dcn.py`, `film.py`, `losses.py`, `net.py`).
- **Constraints:** Ensure computational efficiency, proper tensor broadcasting across cross-sections, and adherence to `torch.nn.Module` standards.

---

## 3. Data & Backtest Engineer (`backtest-engineer`)
- **Primary Responsibility:** Implement purged time-series splitters, feature pipelines, and convex portfolio optimization.
- **Key Deliverables:** Code in `src/neuralfactor/data/` and `src/neuralfactor/backtest/`.
- **Constraints:** Must strictly enforce purging and embargoing in splitters, and penalize transaction costs and turnover in portfolio weights.

---

## 4. Code Reviewer & Verifier (`code-reviewer`)
- **Primary Responsibility:** Audit pull requests and modified files for lookahead leakage, style violations, and missing tests.
- **Key Deliverables:** Test coverage in `tests/`, review feedback, and verification reports.
- **Constraints:** Enforce zero-leakage tolerance and ensure CI passes.
