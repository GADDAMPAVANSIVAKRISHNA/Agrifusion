# AgriFusion Phase 7 Step 4 — Protected Ground-Truth Label Access Audit

- **First Authorized Ground-Truth Access (UTC):** `2026-12-19T05:20:18.857102+00:00`
- **Current Stage B Verification Run (UTC):** `2026-12-19T05:20:18.857102+00:00` (First Access Event: `True`)
- **Pre-Access Condition Met:** Stage A sealed (`2026-12-19T05:19:51.771955+00:00`) and verified against `AGRIFUSION_CONFIRMATORY_PREDICTION_CHECKSUMS.json` (`28/28` files).
- **Protected Artifact Accessed:** `services/api/model_development/phase7_step1_output/protected/AGRIFUSION_CONFIRMATORY_PROTECTED_TARGETS.parquet`
- **Protected Artifact SHA-256:** `0c44a8bded99c8f8d770987befebf7f4652a6f6156c91153f49d9c251976a650`
- **Columns Loaded:** `sample_uid`, `ph_clean`, `oc_pct_clean` ONLY.
- **Records Joined:** `948` unique `sample_uid` values (`0` duplicates, `0` missing pH labels, `0` missing OC labels, exact canonical ordering verified).
- **Target Distribution Summary (`n=948` Cohort A / `n=946` Cohort C Land):**
  - `ph_clean` (Cohort A, `n=948`): mean `6.661341`, std(ddof=1) `1.076521`, median `6.700000`, min `4.6800`, max `9.4200`.
  - `oc_pct_clean` (Cohort A, `n=948`): mean `0.752791`, std(ddof=1) `0.593358`, median `0.705000`, min `0.0400`, max `4.3646`.
- **Dataset Status Amendment:** CONFIRMATORY DATASET EVALUATED — this 948-sample geographical confirmatory dataset must henceforth be treated as an evaluated external confirmatory benchmark and NEVER described as an untouched future test dataset again.
- **Security Policy:** Raw ground-truth labels, sample-level predictions, and sample-level residuals are retained strictly in `services/api/model_development/phase7_step4_output/private/` and excluded from public endpoints and public charts.
