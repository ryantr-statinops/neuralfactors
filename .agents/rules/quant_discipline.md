# Rules & Non-Negotiable Quantitative Constraints

These rules are strictly enforced for all code generated or reviewed in this repository.

---

## 1. Point-in-Time Causality (Zero Lookahead Bias)
- **Features ($X_{i, t}$):** All technical, liquidity, or accounting factors must be computed strictly using backward-looking windows $[t-W, t]$.
- **Macro Context ($Z_t$):** Rolling means, rolling standard deviations, and percentile rankings for macroeconomic variables must only use past data.
- **Normalization:** Cross-sectional standardization (mean zero, unit variance) must only be calculated across assets present at timestamp $t$. Never fit a scaler across the full historical dataset.

---

## 2. Walk-Forward Validation Discipline
- **No K-Fold or Random Shuffling:** Time series ordering must always be preserved.
- **Purging:** When using forward labels of horizon $H$, training samples within the $[t_{\text{test\_start}} - H, t_{\text{test\_start}}]$ window must be purged.
- **Embargoing:** A post-test buffer of at least 5–10 trading days must be dropped before starting the subsequent training fold.

---

## 3. Net-of-Cost Evaluation
- **Fee Schedules:** Gross alpha returns are inadmissible. Backtests must deduct transaction fees:
  - ETFs: 5–10 bps per side.
  - Equities: 15–25 bps per side.
- **Turnover Metrics:** Tearsheets must report annualized turnover and the breakeven cost limit where net Sharpe drops to zero.

---

## 4. Code & Environment Reproducibility
- **Deterministic Environments:** Always verify dependencies against `uv.lock` or container builds (`Dockerfile`) to prevent version drift in numerical outputs.
- **No Large Data or Weight Commits:** Never commit `.parquet`, `.csv`, `.h5`, or `.pth` files.
- **Tooling Compliance:** All Python files must pass `ruff check .` and `black --check .`.
- **Typing & Tensor Shapes:** Document tensor shapes in comments (e.g., `# [N, K]` or `# [B, N, K]`).
