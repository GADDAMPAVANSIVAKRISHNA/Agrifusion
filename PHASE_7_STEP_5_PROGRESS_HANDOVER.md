# Phase 7 Step 5 Progress Handover

- **Updated (UTC):** `2026-12-19T06:02:11.076864+00:00`
- **Current Stage:** `PHASE 7 STEP 5 STATISTICAL DELIVERABLES COMPLETED — RUNNING FINAL VERIFICATION`
- **Completed Statistical Analyses:** Prior Checksum Gates, Historical Ridge Audit (`0.261733`), Manifest Freeze, Step 4 Metric Reproduction (`20/20`, `max_abs_diff = 0.0` / `<= 1e-12`), `1,000`-rep Spatial Block Bootstrap (`Cohort A/C/B/Out3`) + `5,000`-rep Sensitivity, Paired Block Sign-Flip (`10,000` perms) + Centered Studentized Bootstrap + Wilcoxon + Holm-Bonferroni (`dual-verified`), Moran's I (`EPSG:7755`, `999` perms), Dominant-Block & 57-Block LOBO Influence, High-OC & Soil Category Bootstrap, Temporal Sensitivity (`946` & `634` matched), Multitask Assessment, `20` PNG+SVG Charts, All Reports
- **Remaining Analyses:** Automated tests (`Py3.14`, `Py3.11.9`, `model_evaluation`, API container), frontend lint/tsc, Docker/DB/Streamlit integrity verification (do NOT start Phase 7 Step 6)
- **Current Running Processes:** None
- **Random Seeds:** `42`
- **Input Paths:** `services/api/model_development/phase7_step4_output/private/confirmatory_evaluated_residuals_{primary,all_scenarios}.parquet`
- **Output Root:** `services/api/model_development/phase7_step5_output/`
- **Runtime (Statistics):** `151.27 s`
- **Exact Recovery Command:** `C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest services/api/tests/test_phase7_step5_statistical_analysis.py -v`
