# AgriFusion Historical Metric Correction & Verification Audit

## 1. Resolution of `S1_ridge_oc_pct_clean` Retrospective Test MAE (`0.271733` vs `0.261733`)
- **Authoritative Verified Value:** **`0.2617333881241847`** (`0.261733`), representing the `n=1,500` retrospective held-out evaluation of `S1_ridge_oc_pct_clean` (`oc_pct_clean`, RMSE `0.358985`, R² `0.026624`, bias `+0.046550`).
- **Cross-Artifact Verification (`0.000e+00` discrepancy across all frozen files):**
  - `AGRIFUSION_FINAL_MODEL_COMPARISON.csv` (Step 8 source of truth): `0.2617333881241847`
  - `model_evaluation/results/model_comparison.csv` (98 heads): `0.2617333881241847`
  - `model_evaluation/results/regression_results.csv` (98 heads): `0.2617333881241847`
  - `AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json` (`Step 1` frozen): `0.2617333881241847`
  - `AGRIFUSION_CONFIRMATORY_RETROSPECTIVE_COMPARISON.md` (`Step 4` deliverable): `0.261733`
  - `AGRIFUSION_CONFIRMATORY_OC_RESULTS.csv` (`Step 4` deliverable): `0.2617333881241847`
- **Root Cause Classification:** The figure `0.271733` appeared strictly as a single-digit transcription slip inside the Step 4 final summary message table (`0.271733` vs authoritative `0.261733`). All saved research CSV, JSON, and Markdown deliverables across Phase 6 Step 8, `model_evaluation/`, and Phase 7 Steps 1–4 already store the exact authoritative value `0.2617333881241847`. Zero original frozen files were edited and all prior SHA-256 checksums (`26/26`, `44/44`, `56/56`, `66/66`, `37/37`) remain untouched.

## 2. Full 98-Head Cross-Check & Dual-Head Metadata Note
- **98-Head Automated Cross-Check:** Verified `0.000e+00` maximum absolute difference between `AGRIFUSION_FINAL_MODEL_COMPARISON.csv` and `model_evaluation/results/{model_comparison,regression_results}.csv` across `dev_cv_mae`, `dev_val_mae`, `retrospective_test_mae`, `retrospective_test_rmse`, `retrospective_test_r2`, and `retrospective_test_bias`.
- **Clarification on Pre-Evaluation Bundle-Level Summary Fields:** Inside `AGRIFUSION_CONFIRMATORY_MODEL_REGISTRY.json` and `AGRIFUSION_CONFIRMATORY_EVALUATION_PROTOCOL.md`, the two dual-head bundles (`S7_M03` and `S7_M05`) stored single bundle-level summary scalars (`0.534672`/`0.470312` for `M03`, `0.548034`/`0.488448` for `M05`) corresponding solely to their `ph_clean` head, without repeating the separate `oc_pct_clean` head values (`dev_val_mae = 0.244493`/`0.248365`, `retro_test_mae = 0.225146`/`0.227998`). Both separate physical heads are presented explicitly alongside Step 4 results in [AGRIFUSION_CORRECTED_HISTORICAL_COMPARISON.csv](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_CORRECTED_HISTORICAL_COMPARISON.csv).
- **S6_D05_moddrop15_ph_clean CV Scope Note:** `S6_D05_moddrop15_ph_clean` was evaluated as a Step 6 validation ablation experiment without a separate 5-fold CV run (`dev_cv_mae` is `null` / `N/A`, never fabricated).

## 3. Corrected Multi-Stage Reference Table (10 Evaluated Confirmatory Heads)
| model_id | head_id | target_name | dev_cv_mae | dev_val_mae_1500 | retro_test_mae_1500 | confirmatory_cohortA_mae_948 | confirmatory_block_weighted_mae |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| S4_opt_xgboost_ph_clean | S4_opt_xgboost_ph_clean | ph_clean | 0.543265 | 0.518648 | 0.480112 | 0.543347 | 0.729054 |
| S6_D01_ph_clean | S6_D01_ph_clean | ph_clean | 0.570342 | 0.545519 | 0.488652 | 0.561949 | 0.762473 |
| S6_D05_moddrop15_ph_clean | S6_D05_moddrop15_ph_clean | ph_clean | N/A | 0.540521 | 0.503976 | 0.567045 | 0.778523 |
| S7_M03 | S7_M03__ph_clean | ph_clean | 0.579525 | 0.534672 | 0.470312 | 0.618444 | 0.770252 |
| S7_M05 | S7_M05__ph_clean | ph_clean | 0.576112 | 0.548034 | 0.488448 | 0.552206 | 0.757910 |
| S7_M05 | S7_M05__oc_pct_clean | oc_pct_clean | 0.274693 | 0.248365 | 0.227998 | 0.294027 | 0.334727 |
| S6_D01_oc_pct_clean | S6_D01_oc_pct_clean | oc_pct_clean | 0.275123 | 0.243548 | 0.228229 | 0.298750 | 0.337277 |
| S7_M03 | S7_M03__oc_pct_clean | oc_pct_clean | 0.276484 | 0.244493 | 0.225146 | 0.302750 | 0.328902 |
| S1_ridge_oc_pct_clean | S1_ridge_oc_pct_clean | oc_pct_clean | 0.295738 | 0.274135 | 0.261733 | 0.324984 | 0.401415 |
| S5_A10_random_forest_oc_pct_clean | S5_A10_random_forest_oc_pct_clean | oc_pct_clean | 0.277044 | 0.256061 | 0.238250 | 0.330880 | 0.365506 |