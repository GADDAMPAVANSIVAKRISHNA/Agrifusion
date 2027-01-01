# Spatial & Temporal OOD Diagnostics Summary

Reuses frozen Step 2 `train`-only (`n=7,000`) envelope (`ood_train_envelope_v1.json`) without refitting or confirmatory label tuning.

- **Exact Step 2 Baseline Re-Audited (`validation`, `n=1,500`):** **`151/1500` (`10.07%`)**; `10` multi-flag rows; `0` outside India bbox. See `AGRIFUSION_STEP_2_OOD_CORRECTIVE_ADDENDUM.md`.
- **Weather Date-Shift OOD Sensitivity (`n=160` matched dev rows):** Scenario A = **`13`**, Scenario B = **`13`**, Scenario C = **`13`** (`0` net flag flips from weather window shift alone).
- **Spatial OOD Status for Field 11 & Field 43:** **`WAITING_FOR_AUTHORIZATION`** (no research-compatible feature vector extracted for Field 11/43 yet; never run OOD detector on incompatible live PC/Element84 data!).
- **Confidence Disclaimer:** `calibrated_confidence_pct = None` always. OOD flags do **not** measure prediction error magnitude.
