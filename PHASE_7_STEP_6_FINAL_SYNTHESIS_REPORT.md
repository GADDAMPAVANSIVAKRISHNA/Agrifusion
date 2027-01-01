# Phase 7 Step 6 — Final Research Evaluation Synthesis Report

- **Generated (UTC):** `2026-12-19T07:37:05.596488+00:00`
- **Status:** Synthesis reports, consolidated read-only data package, 3 architecture diagrams (6 PNG+SVG), 8 aggregate synthesis charts (16 PNG+SVG), upgraded Streamlit dashboard v2 (`model_evaluation/app_v2.py`), Windows launcher (`start_model_performance_dashboard.ps1`), and Phase 8 handover generated cleanly.
- **No retraining, zero new confirmatory predictions, zero new satellite/weather extraction, zero Phase 8 work started.**
- **All 8 prior checksum gates passed before generation:** Step 1 (`26/26`), Step 2 (`44/44`), Step 3 (`56/56`), Step 4 (`66/66`), Step 5 (`71/71`), Step 8 (`37/37`), Selected Models/Preprocessors (`25/25`), Step 4 Predictions (`28/28`).
- **Step 5 Handover Addendum:** [PHASE_7_STEP_5_VERIFICATION_ADDENDUM.md](file:///C:/OpenFarm/OpenFarm/PHASE_7_STEP_5_VERIFICATION_ADDENDUM.md) (sealed Step 5 handover left unmodified).
- **Authoritative Ridge Retrospective MAE:** **`0.2617333881241847`**.
- **PDF Generation Method:** `Microsoft Edge headless print-to-pdf (embedded PNG charts & styled tables)` → [AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.pdf](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_FINAL_SCIENTIFIC_EVALUATION_REPORT.pdf) (`3,105,209` bytes).

## Key Consolidated Findings
- **Soil pH (`Cohort_A, n=948`):** `S4_opt_xgboost_ph_clean` numerical leader (`MAE 0.543347`, `RMSE 0.678868`, `R² 0.601907`, `Eq-Blk MAE 0.729054`).
- **Organic Carbon (`Cohort_A, n=948`):** `S7_M05` lowest sample-weighted MAE (`0.294027`), `S7_M03` lowest RMSE (`0.524030`), highest R² (`0.219204`), and lowest equal-block MAE (`0.328902`); `S6_D01_oc_pct_clean` preserved as formally selected primary OC model. All 5 OC R² 95% CIs include zero.
- **Statistical Significance:** Primary `0/4`, Secondary `0/4`, Exploratory `1/5` (`E4` sample-weighted `p_holm=0.012999` vs equal-block `0.191981`).
- **Spatial & Temporal Integrity:** Moran's I significant on all 10 heads under primary `k=6` NN (`p=0.001` sample level); `471/948` (`49.68%`) in 3 blocks; `634` strictly pre-Day-0 vs `312` Day-0 spectral land sites.
