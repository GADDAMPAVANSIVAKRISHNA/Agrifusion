# AgriFusion Phase 7 Step 4 — Dedicated Organic Carbon Underprediction & High-OC Analysis

## 1. Observed Organic Carbon Distribution vs Model Variance Compression
- **Measured Confirmatory OC Distribution (`Cohort A n=948`):** mean `0.7528%`, std `0.5934%`, median `0.7050%`, range `[0.0400%, 4.3646%]`.
- **Prevalence of Elevated Carbon:** **`388/948` (`40.93%`)** exceed pre-registered `High (>0.75%)`, and **`139/948` (`14.66%`)** exceed exploratory `High (>=1.00%)`.

## 2. Severe Prediction Dispersion Collapse (`pred_std / obs_std`) — Cohort A
| model_id | n_samples | mae | rmse | mean_bias_pred_minus_true | pred_std | obs_std | pred_obs_std_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S7_M05 | 948 | 0.294027 | 0.542173 | -0.058823 | 0.230343 | 0.593358 | 0.388203 |
| S6_D01_oc_pct_clean | 948 | 0.298750 | 0.530255 | -0.042663 | 0.264068 | 0.593358 | 0.445040 |
| S7_M03 | 948 | 0.302750 | 0.524030 | -0.077828 | 0.280783 | 0.593358 | 0.473211 |
| S1_ridge_oc_pct_clean | 948 | 0.324984 | 0.564542 | 0.000108 | 0.289829 | 0.593358 | 0.488456 |
| S5_A10_random_forest_oc_pct_clean | 948 | 0.330880 | 0.562619 | 0.013666 | 0.207487 | 0.593358 | 0.349682 |

## 3. High-Organic-Carbon Regime Errors (`>0.75%` Pre-Registered & `>=1.00%` Exploratory)
| cohort_id | subgroup | category_status | model_id | n_samples | mae | rmse | mean_bias_pred_minus_true | mean_true | mean_pred |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cohort_A | High (>0.75%) | pre_registered | S6_D01_oc_pct_clean | 388 | 0.401206 | 0.737286 | -0.312812 | 1.169366 | 0.856554 |
| Cohort_A | High (>0.75%) | pre_registered | S5_A10_random_forest_oc_pct_clean | 388 | 0.409451 | 0.776499 | -0.295880 | 1.169366 | 0.873486 |
| Cohort_A | High (>0.75%) | pre_registered | S7_M05 | 388 | 0.413503 | 0.780435 | -0.340037 | 1.169366 | 0.829329 |
| Cohort_A | High (>0.75%) | pre_registered | S7_M03 | 388 | 0.424431 | 0.731995 | -0.359205 | 1.169366 | 0.810161 |
| Cohort_A | High (>0.75%) | pre_registered | S1_ridge_oc_pct_clean | 388 | 0.439750 | 0.791612 | -0.258395 | 1.169366 | 0.910971 |
| Cohort_A | High (>=1.00%) [Exploratory] | exploratory | S6_D01_oc_pct_clean | 139 | 0.821073 | 1.202425 | -0.802731 | 1.750230 | 0.947499 |
| Cohort_A | High (>=1.00%) [Exploratory] | exploratory | S7_M03 | 139 | 0.831285 | 1.180695 | -0.820743 | 1.750230 | 0.929487 |
| Cohort_A | High (>=1.00%) [Exploratory] | exploratory | S1_ridge_oc_pct_clean | 139 | 0.851094 | 1.281389 | -0.848316 | 1.750230 | 0.901914 |
| Cohort_A | High (>=1.00%) [Exploratory] | exploratory | S5_A10_random_forest_oc_pct_clean | 139 | 0.853308 | 1.270321 | -0.847022 | 1.750230 | 0.903208 |
| Cohort_A | High (>=1.00%) [Exploratory] | exploratory | S7_M05 | 139 | 0.885253 | 1.278375 | -0.881415 | 1.750230 | 0.868816 |
| Cohort_C | High (>0.75%) | pre_registered | S6_D01_oc_pct_clean | 388 | 0.401206 | 0.737286 | -0.312812 | 1.169366 | 0.856554 |
| Cohort_C | High (>0.75%) | pre_registered | S5_A10_random_forest_oc_pct_clean | 388 | 0.409451 | 0.776499 | -0.295880 | 1.169366 | 0.873486 |
| Cohort_C | High (>0.75%) | pre_registered | S7_M05 | 388 | 0.413503 | 0.780435 | -0.340037 | 1.169366 | 0.829329 |
| Cohort_C | High (>0.75%) | pre_registered | S7_M03 | 388 | 0.424431 | 0.731995 | -0.359205 | 1.169366 | 0.810161 |
| Cohort_C | High (>0.75%) | pre_registered | S1_ridge_oc_pct_clean | 388 | 0.439750 | 0.791612 | -0.258395 | 1.169366 | 0.910971 |
| Cohort_C | High (>=1.00%) [Exploratory] | exploratory | S6_D01_oc_pct_clean | 139 | 0.821073 | 1.202425 | -0.802731 | 1.750230 | 0.947499 |
| Cohort_C | High (>=1.00%) [Exploratory] | exploratory | S7_M03 | 139 | 0.831285 | 1.180695 | -0.820743 | 1.750230 | 0.929487 |
| Cohort_C | High (>=1.00%) [Exploratory] | exploratory | S1_ridge_oc_pct_clean | 139 | 0.851094 | 1.281389 | -0.848316 | 1.750230 | 0.901914 |
| Cohort_C | High (>=1.00%) [Exploratory] | exploratory | S5_A10_random_forest_oc_pct_clean | 139 | 0.853308 | 1.270321 | -0.847022 | 1.750230 | 0.903208 |
| Cohort_C | High (>=1.00%) [Exploratory] | exploratory | S7_M05 | 139 | 0.885253 | 1.278375 | -0.881415 | 1.750230 | 0.868816 |

## 4. Scientific Interpretation
- All 5 frozen OC models systematically overpredict low OC (`<0.40%`, `n=223`, mean bias `+0.31` to `+0.44` pp) and **severely underpredict high OC**: `-0.26` to `-0.36` pp on `>0.75%` (`n=388`) and **`-0.80` to `-0.88` pp** on `>=1.00%` (`n=139`, `MAE = 0.82–0.89`, `RMSE = 1.18–1.28`).
- Predicted standard deviation is compressed to **`35%–49%`** of observed OC dispersion (`0.207%–0.290%` vs `0.593%`), demonstrating strong conditional mean reversion under L2/Huber training losses when predicting surface satellite/climate proxies of organic carbon across humid high-SOC northeastern/eastern uplands without post-hoc calibration.