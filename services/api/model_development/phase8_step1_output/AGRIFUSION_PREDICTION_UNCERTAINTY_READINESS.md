# Prediction Uncertainty Readiness & Calibration Plan (Gate 10)

- **Current Status:** **BLOCKED.** Zero frozen, development-only calibrated conformal or quantile prediction-interval models exist among the `92` saved bundles.
- **No Valid Untouched Calibration Pool Available Locally:**
  - `948` confirmatory labels are **permanently evaluated** (MUST NOT be reused for calibration).
  - `1,500` retrospective test labels were **exposed on `2026-12-17`** (MUST NOT be treated as untouched calibration data).
  - `7,000` train / `1,500` val rows were already used for fitting and Step 8 model selection.
- **Mandatory Guardrails:**
  - Never present Phase 7 Step 5 population metric bootstrap CIs as individual field prediction intervals.
  - Never manufacture percentage "confidence" scores.
  - When inputs exceed training envelope (`min/max` or `|z| > 5`), return explicit `high_uncertainty_ood = true` warning and recommend laboratory testing.
- **Future Calibration Plan:** Reserve a **new independent, spatially disjoint calibration split** (outside 10k & 948 blocks) for split-conformal prediction intervals before enabling farmer-facing uncertainty bands.
