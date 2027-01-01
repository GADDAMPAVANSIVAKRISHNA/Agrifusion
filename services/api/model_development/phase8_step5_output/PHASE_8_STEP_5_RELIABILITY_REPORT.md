# Phase 8 Step 5 — Prediction Uncertainty, Reliability Assessment, Shift Diagnostics & Calibration Readiness Report

**Status:** `COMPLETED` (Stages 5A–5F complete; **Gate 10 & Gate 15 strictly `BLOCKED`**; **Phase 8 Step 6 NOT started**).
**Note on Prompt Scope:** The received prompt text ended at `"Perform historical checksum"` inside Section 4; this run completed the full authorized Stages 5A–5F reliability, covariate shift, OOD, stability, disagreement, policy, and synthetic conformal calibration-readiness scope without modifying sealed prior artifacts.
**Package:** `agrifusion_reliability/` (`v1.0.0`, contract `8.5.0-v1`).
**Output Directory:** `services/api/model_development/phase8_step5_output/`.

## 1. Executive Scientific Distinction
**Engineering reliability diagnostics ≠ statistically calibrated prediction uncertainty.**
- This step delivers deterministic input-readiness checks, multi-method OOD/shift diagnostics, perturbation stability, single-modality dropout deltas, cross-model disagreement, non-coordinate spatial compatibility, and a composite 7-pillar withholding policy.
- **No real calibrated prediction intervals or confidence percentages are produced** (`calibration_status = CALIBRATION_UNAVAILABLE_BLOCKED`, `calibrated_prediction_interval = null`, `calibrated_confidence_pct = null`).

## 2. Verified Key Metrics
- **Historical Integrity:** `13` suites verified (`596/596` unique-per-suite checks; `601` raw manifest entries counting `5` duplicate refs in `AGRIFUSION_FINAL_MODEL_ARTIFACT_MANIFEST.json`); post-run model bundle hashes unchanged = `True`.
- **Wrapper Parity vs Sealed Step 4 (`n=128`, 10 heads):** `max_abs_diff = 0.0` (`<= 1e-6`).
- **Covariate Shift (`train n=7,000` vs `val n=1,500`, target-free):** `{'STABLE': 60, 'MINOR': 54, 'MAJOR': 12}`.
- **Multi-Method OOD (`validation n=1,500`):** `126`-col legacy univariate union = **`151/1,500`** (`10.07%`, exact match with Step 3 addendum!); `126`-col any multi-method = **`152/1,500`**; `44`-col any multi-method = **`40/1,500`**.
- **Composite Reliability Decisions (`1,280` head decisions = `128 × 10`):** `{'WITHHELD_UNRELIABLE': 4, 'RESEARCH_ONLY_SUPPRESSED': 254, 'EXPERIMENTAL_LOW_RELIABILITY': 7, 'EXPERIMENTAL_CAUTION': 287, 'EXPERIMENTAL_ELIGIBLE': 728}`.
- **Cross-Model Disagreement (`n=128`):** pH (`5` active models) median range = `0.423519` pH, p95 = `1.015624` pH; OC (`3` active models) median range = `0.063931` % OC, p95 = `0.241066` % OC.
- **Synthetic Conformal Software Check (`SYNTHETIC_FRAMEWORK_TEST_ONLY`):** split 90% coverage = `0.9`; block-exchangeable 90% coverage = `0.9325`.
- **Strict Isolation:** `targets_accessed = False`, `test_or_confirmatory_accessed = False`, `external_rpcs_performed = 0`, `contains_raw_gps = False`.
- **Updated Deployment Gates (`15`):** `{'PASS': 1, 'PARTIAL': 9, 'BLOCKED': 2, 'NOT_TESTED': 3}`.
