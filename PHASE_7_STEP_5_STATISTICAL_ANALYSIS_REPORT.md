# Phase 7 Step 5 — Formal Statistical Significance, Uncertainty & Robustness Report

- **Generated (UTC):** `2026-12-19T06:02:11.076864+00:00`
- **Evaluated Benchmark Status:** **PERMANENTLY EVALUATED** (Phase 7 Step 4 confirmatory cohort `n=948` / `59` blocks; zero retraining, zero new inference, zero extraction).
- **Step 4 Metric Reproduction Check:** `20/20` Cohort A & C head metrics reproduced exactly from saved residuals (`max_abs_diff = 2.137e-15 <= 1e-12`).
- **Historical Ridge Audit:** Authoritative `S1_ridge_oc_pct_clean` retrospective test MAE verified as **`0.2617333881241847`** across all frozen source CSV/JSON/MD deliverables (details in `AGRIFUSION_HISTORICAL_METRIC_CORRECTION_AUDIT.md`).

## 1. All Ten Prediction Heads — MAE & `95%` Spatial Block-Bootstrap CIs (`Cohort A, n=948, 59 Blocks`)
| target_name | model_id | point_estimate | ci_95_lower | ci_95_upper | bootstrap_se | n_valid_replicates | n_undefined_replicates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oc_pct_clean | S7_M05 | 0.294027 | 0.187965 | 0.543173 | 0.093628 | 1000 | 0 |
| oc_pct_clean | S6_D01_oc_pct_clean | 0.298750 | 0.195427 | 0.532138 | 0.087616 | 1000 | 0 |
| oc_pct_clean | S7_M03 | 0.302750 | 0.203386 | 0.509939 | 0.080507 | 1000 | 0 |
| oc_pct_clean | S1_ridge_oc_pct_clean | 0.324984 | 0.212927 | 0.578780 | 0.094541 | 1000 | 0 |
| oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 0.330880 | 0.217005 | 0.601475 | 0.098981 | 1000 | 0 |
| ph_clean | S4_opt_xgboost_ph_clean | 0.543347 | 0.462813 | 0.687732 | 0.056999 | 1000 | 0 |
| ph_clean | S7_M05 | 0.552206 | 0.471401 | 0.670744 | 0.052317 | 1000 | 0 |
| ph_clean | S6_D01_ph_clean | 0.561949 | 0.479833 | 0.717214 | 0.060310 | 1000 | 0 |
| ph_clean | S6_D05_moddrop15_ph_clean | 0.567045 | 0.475103 | 0.703036 | 0.057819 | 1000 | 0 |
| ph_clean | S7_M03 | 0.618444 | 0.513106 | 0.752632 | 0.059387 | 1000 | 0 |

## 2. All Ten Prediction Heads — R² & `95%` Spatial Block-Bootstrap CIs (`Cohort A`)
| target_name | model_id | point_estimate | ci_95_lower | ci_95_upper | bootstrap_se | n_valid_replicates | n_undefined_replicates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oc_pct_clean | S7_M03 | 0.219204 | -0.366551 | 0.303613 | 0.188524 | 1000 | 0 |
| oc_pct_clean | S6_D01_oc_pct_clean | 0.200545 | -0.367120 | 0.361779 | 0.192654 | 1000 | 0 |
| oc_pct_clean | S7_M05 | 0.164203 | -0.034563 | 0.332276 | 0.096569 | 1000 | 0 |
| oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 0.099977 | -0.321263 | 0.182953 | 0.130222 | 1000 | 0 |
| oc_pct_clean | S1_ridge_oc_pct_clean | 0.093814 | -0.347780 | 0.185239 | 0.143408 | 1000 | 0 |
| ph_clean | S4_opt_xgboost_ph_clean | 0.601907 | 0.257100 | 0.700493 | 0.115520 | 1000 | 0 |
| ph_clean | S7_M05 | 0.553637 | 0.144043 | 0.668568 | 0.138386 | 1000 | 0 |
| ph_clean | S6_D05_moddrop15_ph_clean | 0.547182 | 0.180709 | 0.655045 | 0.125683 | 1000 | 0 |
| ph_clean | S6_D01_ph_clean | 0.547109 | 0.137969 | 0.662489 | 0.140074 | 1000 | 0 |
| ph_clean | S7_M03 | 0.452730 | 0.064867 | 0.570865 | 0.134067 | 1000 | 0 |

## 3. Registered Primary, Secondary & Separate Exploratory Comparisons (`Cohort A`)
| holm_family | comp_id | target_name | model_a | model_b | delta_mae_a_minus_b | ci_95_lower | ci_95_upper | raw_p_signflip | holm_adjusted_p | holm_adjusted_p_bw_perm | decision_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Primary_Pooled4 | P1 | ph_clean | S4_opt_xgboost_ph_clean | S7_M03 | -0.075096 | -0.134560 | -0.005347 | 0.055594 | 0.222378 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P2 | ph_clean | S4_opt_xgboost_ph_clean | S6_D01_ph_clean | -0.018601 | -0.078786 | 0.039182 | 0.522748 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P3 | oc_pct_clean | S6_D01_oc_pct_clean | S7_M03 | -0.003999 | -0.036922 | 0.026279 | 0.812919 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P4 | oc_pct_clean | S6_D01_oc_pct_clean | S5_A10_random_forest_oc_pct_clean | -0.032130 | -0.096113 | 0.009091 | 0.141986 | 0.425957 | 0.383562 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S1 | oc_pct_clean | S1_ridge_oc_pct_clean | S6_D01_oc_pct_clean | 0.026233 | -0.017263 | 0.078550 | 0.255274 | 0.765823 | 0.376762 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S2a | ph_clean | S7_M05 | S7_M03 | -0.066238 | -0.166182 | 0.011650 | 0.172083 | 0.688331 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S2b | oc_pct_clean | S7_M05 | S7_M03 | -0.008723 | -0.045334 | 0.037890 | 0.665133 | 0.765823 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S3 | ph_clean | S6_D05_moddrop15_ph_clean | S4_opt_xgboost_ph_clean | 0.023697 | -0.028799 | 0.070732 | 0.375962 | 0.765823 | 0.614939 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E1 | oc_pct_clean | S7_M05 | S6_D01_oc_pct_clean | -0.004724 | -0.042122 | 0.035669 | 0.799120 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E2 | ph_clean | S7_M05 | S4_opt_xgboost_ph_clean | 0.008858 | -0.104422 | 0.087315 | 0.859714 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E3 | oc_pct_clean | S7_M03 | S5_A10_random_forest_oc_pct_clean | -0.028130 | -0.097818 | 0.013499 | 0.233677 | 0.701030 | 0.223978 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E4 | oc_pct_clean | S7_M05 | S5_A10_random_forest_oc_pct_clean | -0.036853 | -0.075725 | -0.013844 | 0.002600 | 0.012999 | 0.191981 | Statistically Significant (alpha=0.05) |
| Exploratory_Separate5 | E5 | ph_clean | S6_D05_moddrop15_ph_clean | S7_M03 | -0.051399 | -0.098429 | 0.006418 | 0.113389 | 0.453555 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |

## 4. Residual Spatial Autocorrelation (`Cohort C` Land, Primary `k=6` NN `EPSG:7755`)
| scale | target_name | model_id | n | moran_i | expected_i | z_normal_approx | perm_p_two_sided |
| --- | --- | --- | --- | --- | --- | --- | --- |
| block_centroid_level | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 57 | 0.174100 | -0.017857 | 2.803843 | 0.011000 |
| block_centroid_level | oc_pct_clean | S1_ridge_oc_pct_clean | 57 | 0.164384 | -0.017857 | 2.661924 | 0.011000 |
| block_centroid_level | oc_pct_clean | S7_M03 | 57 | 0.116686 | -0.017857 | 1.965226 | 0.039000 |
| block_centroid_level | oc_pct_clean | S7_M05 | 57 | 0.116331 | -0.017857 | 1.960032 | 0.034000 |
| block_centroid_level | oc_pct_clean | S6_D01_oc_pct_clean | 57 | 0.109764 | -0.017857 | 1.864109 | 0.046000 |
| block_centroid_level | ph_clean | S7_M03 | 57 | 0.250551 | -0.017857 | 3.920540 | 0.001000 |
| block_centroid_level | ph_clean | S6_D05_moddrop15_ph_clean | 57 | 0.244248 | -0.017857 | 3.828473 | 0.001000 |
| block_centroid_level | ph_clean | S6_D01_ph_clean | 57 | 0.241315 | -0.017857 | 3.785636 | 0.001000 |
| block_centroid_level | ph_clean | S7_M05 | 57 | 0.190104 | -0.017857 | 3.037606 | 0.004000 |
| block_centroid_level | ph_clean | S4_opt_xgboost_ph_clean | 57 | 0.159657 | -0.017857 | 2.592890 | 0.014000 |
| sample_level | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 946 | 0.808619 | -0.001058 | 46.720413 | 0.001000 |
| sample_level | oc_pct_clean | S7_M05 | 946 | 0.775911 | -0.001058 | 44.833075 | 0.001000 |
| sample_level | oc_pct_clean | S1_ridge_oc_pct_clean | 946 | 0.775605 | -0.001058 | 44.815404 | 0.001000 |
| sample_level | oc_pct_clean | S6_D01_oc_pct_clean | 946 | 0.757598 | -0.001058 | 43.776340 | 0.001000 |
| sample_level | oc_pct_clean | S7_M03 | 946 | 0.718191 | -0.001058 | 41.502483 | 0.001000 |
| sample_level | ph_clean | S7_M03 | 946 | 0.639167 | -0.001058 | 36.942566 | 0.001000 |
| sample_level | ph_clean | S6_D01_ph_clean | 946 | 0.617338 | -0.001058 | 35.683012 | 0.001000 |
| sample_level | ph_clean | S4_opt_xgboost_ph_clean | 946 | 0.612710 | -0.001058 | 35.415983 | 0.001000 |
| sample_level | ph_clean | S6_D05_moddrop15_ph_clean | 946 | 0.587649 | -0.001058 | 33.969886 | 0.001000 |
| sample_level | ph_clean | S7_M05 | 946 | 0.562539 | -0.001058 | 32.520940 | 0.001000 |

## 5. Publication Charts (`20` PNG + `20` SVG)
- `services/api/model_development/phase7_step5_output/charts/fig01_ph_mae_with_ci95.png`
- `services/api/model_development/phase7_step5_output/charts/fig02_oc_mae_with_ci95.png`
- `services/api/model_development/phase7_step5_output/charts/fig03_ph_rmse_with_ci95.png`
- `services/api/model_development/phase7_step5_output/charts/fig04_oc_rmse_with_ci95.png`
- `services/api/model_development/phase7_step5_output/charts/fig05_r2_uncertainty_comparison.png`
- `services/api/model_development/phase7_step5_output/charts/fig06_paired_model_difference_forest.png`
- `services/api/model_development/phase7_step5_output/charts/fig07_holm_adjusted_significance.png`
- `services/api/model_development/phase7_step5_output/charts/fig08_spatial_bootstrap_distributions.png`
- `services/api/model_development/phase7_step5_output/charts/fig09_sample_vs_block_weighted_ci.png`
- `services/api/model_development/phase7_step5_output/charts/fig10_dominant_block_influence.png`
- `services/api/model_development/phase7_step5_output/charts/fig11_lobo_performance_stability.png`
- `services/api/model_development/phase7_step5_output/charts/fig12_residual_spatial_autocorrelation_morans_i.png`
- `services/api/model_development/phase7_step5_output/charts/fig13_ph_residual_distribution.png`
- `services/api/model_development/phase7_step5_output/charts/fig14_oc_residual_distribution.png`
- `services/api/model_development/phase7_step5_output/charts/fig15_oc_variance_compression.png`
- `services/api/model_development/phase7_step5_output/charts/fig16_high_carbon_underprediction.png`
- `services/api/model_development/phase7_step5_output/charts/fig17_ood_performance_comparison.png`
- `services/api/model_development/phase7_step5_output/charts/fig18_missing_modality_robustness.png`
- `services/api/model_development/phase7_step5_output/charts/fig19_temporal_sensitivity_paired_ci.png`
- `services/api/model_development/phase7_step5_output/charts/fig20_multitask_architecture_comparison.png`