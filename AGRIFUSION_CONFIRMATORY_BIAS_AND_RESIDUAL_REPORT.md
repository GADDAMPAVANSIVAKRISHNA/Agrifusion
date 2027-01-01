# AgriFusion Phase 7 Step 4 — Residual, Category-Bias & Variance-Compression Report

> **Dual Metric Cross-Check Verification:** Every subgroup and cohort metric below was independently recomputed by a second pure-Python formula engine (`max_abs_diff = 4.263e-14 <= 1e-12`).

## 1. Soil pH Error & Bias Across Pre-Registered & `[Exploratory]` Soil pH Ranges (Cohort A, `n=948`)
| subgroup | category_status | model_id | n_samples | mae | rmse | mean_bias_pred_minus_true | pred_std | obs_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Acidic (<5.5) [Exploratory] | exploratory | S7_M05 | 160 | 0.440772 | 0.703909 | 0.382838 | 0.603439 | 0.189943 |
| Acidic (<5.5) [Exploratory] | exploratory | S6_D05_moddrop15_ph_clean | 160 | 0.625627 | 0.808948 | 0.594400 | 0.584290 | 0.189943 |
| Acidic (<5.5) [Exploratory] | exploratory | S4_opt_xgboost_ph_clean | 160 | 0.705267 | 0.824347 | 0.679158 | 0.484476 | 0.189943 |
| Acidic (<5.5) [Exploratory] | exploratory | S7_M03 | 160 | 0.734357 | 1.013583 | 0.642550 | 0.820764 | 0.189943 |
| Acidic (<5.5) [Exploratory] | exploratory | S6_D01_ph_clean | 160 | 0.830938 | 0.977987 | 0.820657 | 0.517660 | 0.189943 |
| Acidic (<6.0) | pre_registered | S7_M05 | 322 | 0.504359 | 0.693295 | 0.134937 | 0.641571 | 0.283927 |
| Acidic (<6.0) | pre_registered | S4_opt_xgboost_ph_clean | 322 | 0.576810 | 0.718645 | 0.436857 | 0.526969 | 0.283927 |
| Acidic (<6.0) | pre_registered | S6_D05_moddrop15_ph_clean | 322 | 0.594816 | 0.754681 | 0.334255 | 0.637323 | 0.283927 |
| Acidic (<6.0) | pre_registered | S6_D01_ph_clean | 322 | 0.653522 | 0.834876 | 0.553274 | 0.563461 | 0.283927 |
| Acidic (<6.0) | pre_registered | S7_M03 | 322 | 0.698230 | 0.906903 | 0.328907 | 0.808622 | 0.283927 |
| Alkaline (>7.5) | pre_registered | S7_M05 | 261 | 0.550490 | 0.748251 | -0.500908 | 0.662866 | 0.390676 |
| Alkaline (>7.5) | pre_registered | S4_opt_xgboost_ph_clean | 261 | 0.567764 | 0.724812 | -0.516706 | 0.597449 | 0.390676 |
| Alkaline (>7.5) | pre_registered | S6_D05_moddrop15_ph_clean | 261 | 0.570333 | 0.763586 | -0.512486 | 0.637406 | 0.390676 |
| Alkaline (>7.5) | pre_registered | S7_M03 | 261 | 0.575416 | 0.776694 | -0.528698 | 0.675840 | 0.390676 |
| Alkaline (>7.5) | pre_registered | S6_D01_ph_clean | 261 | 0.590882 | 0.742523 | -0.529176 | 0.638473 | 0.390676 |
| Alkaline (>8.0) [Exploratory] | exploratory | S7_M05 | 87 | 0.516983 | 0.716187 | -0.487227 | 0.615246 | 0.291077 |
| Alkaline (>8.0) [Exploratory] | exploratory | S6_D01_ph_clean | 87 | 0.562122 | 0.717993 | -0.492150 | 0.603995 | 0.291077 |
| Alkaline (>8.0) [Exploratory] | exploratory | S7_M03 | 87 | 0.576359 | 0.762429 | -0.557540 | 0.627798 | 0.291077 |
| Alkaline (>8.0) [Exploratory] | exploratory | S4_opt_xgboost_ph_clean | 87 | 0.578940 | 0.759204 | -0.567287 | 0.596214 | 0.291077 |
| Alkaline (>8.0) [Exploratory] | exploratory | S6_D05_moddrop15_ph_clean | 87 | 0.608144 | 0.829246 | -0.593992 | 0.662421 | 0.291077 |
| Mild Acidic (6.0-6.5) | pre_registered | S6_D01_ph_clean | 114 | 0.508261 | 0.653987 | 0.030403 | 0.676377 | 0.147431 |
| Mild Acidic (6.0-6.5) | pre_registered | S4_opt_xgboost_ph_clean | 114 | 0.570583 | 0.650083 | -0.116202 | 0.670539 | 0.147431 |
| Mild Acidic (6.0-6.5) | pre_registered | S6_D05_moddrop15_ph_clean | 114 | 0.714532 | 0.810183 | -0.234717 | 0.816642 | 0.147431 |
| Mild Acidic (6.0-6.5) | pre_registered | S7_M05 | 114 | 0.758349 | 0.853152 | -0.302778 | 0.840275 | 0.147431 |
| Mild Acidic (6.0-6.5) | pre_registered | S7_M03 | 114 | 0.822534 | 0.911559 | -0.346370 | 0.886194 | 0.147431 |
| Neutral (6.5-7.5) | pre_registered | S6_D01_ph_clean | 251 | 0.438770 | 0.564345 | 0.043442 | 0.579275 | 0.310552 |
| Neutral (6.5-7.5) | pre_registered | S6_D05_moddrop15_ph_clean | 251 | 0.461012 | 0.587230 | 0.030697 | 0.608105 | 0.310552 |
| Neutral (6.5-7.5) | pre_registered | S4_opt_xgboost_ph_clean | 251 | 0.462661 | 0.582977 | -0.096168 | 0.613061 | 0.310552 |
| Neutral (6.5-7.5) | pre_registered | S7_M03 | 251 | 0.468135 | 0.577130 | 0.089262 | 0.600780 | 0.310552 |
| Neutral (6.5-7.5) | pre_registered | S7_M05 | 251 | 0.521745 | 0.649840 | 0.008249 | 0.659520 | 0.310552 |

## 2. Organic Carbon Variance Compression & Category Bias (Cohort A, `n=948`)
| subgroup | category_status | model_id | n_samples | mae | rmse | mean_bias_pred_minus_true | pred_std | obs_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| High (>0.75%) | pre_registered | S6_D01_oc_pct_clean | 388 | 0.401206 | 0.737286 | -0.312812 | 0.230185 | 0.710019 |
| High (>0.75%) | pre_registered | S5_A10_random_forest_oc_pct_clean | 388 | 0.409451 | 0.776499 | -0.295880 | 0.194391 | 0.710019 |
| High (>0.75%) | pre_registered | S7_M05 | 388 | 0.413503 | 0.780435 | -0.340037 | 0.199829 | 0.710019 |
| High (>0.75%) | pre_registered | S7_M03 | 388 | 0.424431 | 0.731995 | -0.359205 | 0.288816 | 0.710019 |
| High (>0.75%) | pre_registered | S1_ridge_oc_pct_clean | 388 | 0.439750 | 0.791612 | -0.258395 | 0.246905 | 0.710019 |
| High (>=1.00%) [Exploratory] | exploratory | S6_D01_oc_pct_clean | 139 | 0.821073 | 1.202425 | -0.802731 | 0.244199 | 0.936474 |
| High (>=1.00%) [Exploratory] | exploratory | S7_M03 | 139 | 0.831285 | 1.180695 | -0.820743 | 0.352906 | 0.936474 |
| High (>=1.00%) [Exploratory] | exploratory | S1_ridge_oc_pct_clean | 139 | 0.851094 | 1.281389 | -0.848316 | 0.272543 | 0.936474 |
| High (>=1.00%) [Exploratory] | exploratory | S5_A10_random_forest_oc_pct_clean | 139 | 0.853308 | 1.270321 | -0.847022 | 0.188484 | 0.936474 |
| High (>=1.00%) [Exploratory] | exploratory | S7_M05 | 139 | 0.885253 | 1.278375 | -0.881415 | 0.215679 | 0.936474 |
| Low (<0.40%) | pre_registered | S7_M05 | 223 | 0.312429 | 0.371884 | 0.310802 | 0.202492 | 0.088546 |
| Low (<0.40%) | pre_registered | S7_M03 | 223 | 0.320844 | 0.421353 | 0.318281 | 0.272500 | 0.088546 |
| Low (<0.40%) | pre_registered | S1_ridge_oc_pct_clean | 223 | 0.335076 | 0.415294 | 0.312588 | 0.262950 | 0.088546 |
| Low (<0.40%) | pre_registered | S6_D01_oc_pct_clean | 223 | 0.339480 | 0.435111 | 0.339480 | 0.268123 | 0.088546 |
| Low (<0.40%) | pre_registered | S5_A10_random_forest_oc_pct_clean | 223 | 0.444513 | 0.477980 | 0.444513 | 0.163340 | 0.088546 |
| Medium (0.40-0.75%) | pre_registered | S7_M05 | 337 | 0.144291 | 0.184757 | 0.020360 | 0.194689 | 0.107763 |
| Medium (0.40-0.75%) | pre_registered | S7_M03 | 337 | 0.150680 | 0.195196 | -0.015982 | 0.201815 | 0.107763 |
| Medium (0.40-0.75%) | pre_registered | S6_D01_oc_pct_clean | 337 | 0.153837 | 0.199533 | 0.015495 | 0.212434 | 0.107763 |
| Medium (0.40-0.75%) | pre_registered | S5_A10_random_forest_oc_pct_clean | 337 | 0.165224 | 0.212287 | 0.084958 | 0.194210 | 0.107763 |
| Medium (0.40-0.75%) | pre_registered | S1_ridge_oc_pct_clean | 337 | 0.186170 | 0.246846 | 0.090956 | 0.250664 | 0.107763 |

## 3. Physically Implausible Prediction Flagging (Zero Silent Clipping)
- Exactly **`2`** out of `9,480` primary predictions (`0.021%`) were flagged physically implausible (`oc_pct_clean < 0.0%`), both from linear `S1_ridge_oc_pct_clean`: `1` on an extreme OOD land coordinate (`ood_flag_z_gt5=True`) and `1` on an offshore coordinate artifact (`offshore_masked`). Both are preserved unclipped and unaltered per protocol.