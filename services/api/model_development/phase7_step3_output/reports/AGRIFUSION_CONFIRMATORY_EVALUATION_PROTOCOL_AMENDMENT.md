# AgriFusion Confirmatory Evaluation Protocol Amendment & Pre-Specified Cohort Specification

> **Pre-Evaluation Scientific Amendment (Phase 7 Step 3, Zero Target Exposure):** All cohort rules and sensitivity analyses below are locked *prior* to accessing the protected Step 1 confirmatory ground-truth labels or generating model predictions in Phase 7 Step 4.

## 1. Frozen Confirmatory Evaluation Cohorts (A–F)

| Cohort | Definition & Rule | Status | Site Count (`n`) | Blocks (`50 km`) | Intended Analysis Role |
|---|---|---|---:|---:|---|
| **Cohort A** | All pre-registered confirmatory sites (`AGRIFUSION_CONFIRMATORY_ELIGIBILITY_MANIFEST.parquet`) | Original Protocol | **`948`** | `59` | **Primary Technical Benchmark** (all `8` models execute with `0` technical failures) |
| **Cohort B** | Complete 5-modality availability (`S1 & S2 & LS & Wx & Ter`) | Original Protocol | **`919`** | `56` | **Complete-Multimodal Subset** (excludes 29 partial monsoon/S1/offshore gap sites) |
| **Cohort C** | Geographic-validity land cohort (excludes `2` Bay of Bengal ocean coordinates `WBM=1`, `MOD44W=1`) | **Step 3 Amendment** | **`946`** | `57` | **Primary Scientifically Valid Agricultural Sensitivity Cohort** |
| **Cohort D** | Strict historical `obs_date < sample_date` (Day-0 `419` satellite items excluded; seq=`919`, wx89=`946`, wx90_cached=`543`) | **Step 3 Amendment** | **`919` / `946`** | `56–57` | **Temporal Leakage Sensitivity** (isolates Day-0 portal/campaign date ambiguity) |
| **Cohort E** | Model-specific technically compatible (`948` all 8 models) vs zero-imputation geovalid (`873` XGB/Ridge, `919` M03/M05/D05, `946` D01/A10) | Step 3 Registry | `948` / `873–946` | `59` | Model-specific readiness & imputation attribution |

## 2. Cohort F — Common Paired-Comparison Intersections (7 Pre-Specified Hypothesis Tests)

| Tier | Model A | Model B | Cohort A Paired (`n`) | Cohort C Geovalid (`n`) | Cohort B Complete-5 (`n`) | Cohort D Seq-Pre-Day0 (`n`) | Zero-Imputation Intersection (`n`) |
|---|---|---|---:|---:|---:|---:|---:|
| `primary` | `S4_opt_xgboost_ph_clean` | `S7_M03__ph_clean` | 948 | 946 | 919 | 919 | 873 |
| `primary` | `S4_opt_xgboost_ph_clean` | `S6_D01_ph_clean` | 948 | 946 | 919 | 919 | 873 |
| `primary` | `S6_D01_oc_pct_clean` | `S7_M03__oc_pct_clean` | 948 | 946 | 919 | 919 | 919 |
| `primary` | `S6_D01_oc_pct_clean` | `S5_A10_random_forest_oc_pct_clean` | 948 | 946 | 919 | 919 | 946 |
| `secondary` | `S1_ridge_oc_pct_clean` | `S6_D01_oc_pct_clean` | 948 | 946 | 919 | 919 | 873 |
| `secondary` | `S7_M05` | `S7_M03` | 948 | 946 | 919 | 919 | 919 |
| `secondary` | `S6_D05_moddrop15_ph_clean` | `S4_opt_xgboost_ph_clean` | 948 | 946 | 919 | 919 | 873 |

## 3. Finalized Statistical Specification & Dominant-Block Sensitivity
- **Frozen Primary Metric:** Mean Absolute Error (**MAE**).
- **Frozen Co-Reported Metrics:** RMSE, R², MSE, Mean Signed Bias (`pred - true`), Median AE, `90th` & `95th` percentile `|error|`, `pred_std / true_std`, and residual Spatial Moran's I.
- **Paired Spatial Inference:** `1,000`-replicate paired `50 km` block cluster bootstrap (`seed=42`, whole `spatial_block_50km_id` clusters) with **Holm-Bonferroni** family-wise error adjustment across the `4` primary and `3` secondary comparisons.
- **Dominant-Block Sensitivity Amendment:** Because the top `3` blocks (`ind7755_50km_74_80` = `189`, `ind7755_50km_101_83` = `168`, `ind7755_50km_97_87` = `114`) hold **`49.68%` (`471 / 948`)** of all confirmatory sites, Step 4 MUST also report: (1) sample-weighted vs equal-block-weighted MAE/bias, (2) leave-one-dominant-block-out sensitivity, (3) state-wise descriptive summaries, and (4) explicit cluster-leverage confidence interval caveats.
- **Unavailable/Imputed Handling Rule:** Zero technical execution failures occur on `948` Cohort A samples; therefore paired Cohort A and Cohort C (`n=946`) comparisons evaluate every model cleanly on the identical sample set without post-hoc sample dropping, while imputation-free sensitivity is reported separately on zero-imputation intersections (`873–946`).
