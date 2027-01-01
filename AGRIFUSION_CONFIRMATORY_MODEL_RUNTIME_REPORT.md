# AgriFusion Phase 7 Step 4 — Confirmatory Frozen Model Runtime & Artifact Report

All timing measurements reflect real CPU inference across `n=948` Cohort A samples (`torch.inference_mode()` + `model.eval()` in Python 3.14 for DL; pre-transformed `.predict()` in Python 3.11.9 for Tabular) alongside live Dev Row 0 parity checks prior to confirmatory runs.

| model_id | runtime_env | targets | param_count | artifact_kb | load_seconds | batch_inf_ms_948 | per_record_us | reload_dev0_abs_diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1_ridge_oc_pct_clean | python311_tabular | oc_pct_clean | N/A (Tree/Linear) | 19.5 | 0.0577 | 1.27 | 1.34 | 0.0000000398754728 |
| S4_opt_xgboost_ph_clean | python311_tabular | ph_clean | N/A (Tree/Linear) | 7931.2 | 0.8835 | 6.32 | 6.67 | 0.0000000000000000 |
| S5_A10_random_forest_oc_pct_clean | python311_tabular | oc_pct_clean | N/A (Tree/Linear) | 743.2 | 0.2509 | 72.61 | 76.59 | 0.0000000000000000 |
| S6_D01_oc_pct_clean | python314_torch | oc_pct_clean | 5441 | 36.2 | 0.0197 | 5.65 | 5.95 | 0.0000000000000000 |
| S6_D01_ph_clean | python314_torch | ph_clean | 5441 | 36.2 | 0.0107 | 3.57 | 3.77 | 0.0000000000000000 |
| S6_D05_moddrop15_ph_clean | python314_torch | ph_clean | 49988 | 240.4 | 0.0416 | 81.26 | 85.72 | 0.0000000000000000 |
| S7_M03 | python314_torch | ph_clean,oc_pct_clean | 54405 | 262.5 | 0.0586 | 150.21 | 158.44 | 0.0000000000000000 |
| S7_M05 | python314_torch | ph_clean,oc_pct_clean | 88709 | 405.5 | 0.0584 | 106.94 | 112.81 | 0.0000000000000000 |