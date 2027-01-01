# AgriFusion — Research-Paper-Ready Results Tables

All metrics below are verified verbatim from frozen Phase 6 & Phase 7 aggregate artifacts (`Cohort_A, n=948, 59 blocks`, `1,000` bootstrap reps, `seed=42`). Zero retraining or synthetic scores.

## Table 1. Soil pH Confirmatory Results (`Cohort_A, n=948`)
| Model ID | MAE [95% CI] | MSE | RMSE [95% CI] | R² [95% CI] | Bias | Median AE | P90 AE | P95 AE | pred/obs std | Eq-Blk MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S4_opt_xgboost_ph_clean | 0.543347 [0.462813, 0.687732] | 0.460862 | 0.678868 [0.576911, 0.830093] | 0.601907 [0.257100, 0.700493] | -0.033310 | 0.453105 | 1.119419 | 1.339745 | 0.831335 | 0.729054 |
| S7_M05 | 0.552206 [0.471401, 0.670744] | 0.516743 | 0.718849 [0.622142, 0.870637] | 0.553637 [0.144043, 0.668568] | -0.126301 | 0.449769 | 1.138156 | 1.475343 | 0.996439 | 0.757910 |
| S6_D01_ph_clean | 0.561949 [0.479833, 0.717214] | 0.524301 | 0.724086 [0.618550, 0.894042] | 0.547109 [0.137969, 0.662489] | 0.057394 | 0.443884 | 1.168954 | 1.503204 | 0.811602 | 0.762473 |
| S6_D05_moddrop15_ph_clean | 0.567045 [0.475103, 0.703036] | 0.524216 | 0.724027 [0.617728, 0.870314] | 0.547182 [0.180709, 0.655045] | -0.047660 | 0.456855 | 1.173922 | 1.497191 | 0.922113 | 0.778523 |
| S7_M03 | 0.618444 [0.513106, 0.752632] | 0.633560 | 0.795965 [0.680438, 0.959506] | 0.452730 [0.064867, 0.570865] | -0.051860 | 0.485802 | 1.260737 | 1.638088 | 0.985665 | 0.770252 |

## Table 2. Soil Organic Carbon Confirmatory Results (`Cohort_A, n=948`)
| Model ID | MAE [95% CI] | MSE | RMSE [95% CI] | R² [95% CI] | Bias | Median AE | P90 AE | P95 AE | pred/obs std | Eq-Blk MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S7_M05 | 0.294027 [0.187965, 0.543173] | 0.293952 | 0.542173 [0.264693, 0.951628] | 0.164203 [-0.034563, 0.332276] | -0.058823 | 0.167837 | 0.557699 | 0.905584 | 0.388203 | 0.334727 |
| S6_D01_oc_pct_clean | 0.298750 [0.195427, 0.532138] | 0.281170 | 0.530255 [0.265132, 0.905845] | 0.200545 [-0.367120, 0.361779] | -0.042663 | 0.181382 | 0.570096 | 1.059089 | 0.445040 | 0.337277 |
| S7_M03 | 0.302750 [0.203386, 0.509939] | 0.274608 | 0.524030 [0.286989, 0.877332] | 0.219204 [-0.366551, 0.303613] | -0.077828 | 0.183475 | 0.655339 | 0.971171 | 0.473211 | 0.328902 |
| S1_ridge_oc_pct_clean | 0.324984 [0.212927, 0.578780] | 0.318708 | 0.564542 [0.296336, 0.971643] | 0.093814 [-0.347780, 0.185239] | 0.000108 | 0.209129 | 0.586363 | 1.010494 | 0.488456 | 0.401415 |
| S5_A10_random_forest_oc_pct_clean | 0.330880 [0.217005, 0.601475] | 0.316540 | 0.562619 [0.292886, 0.978160] | 0.099977 [-0.321263, 0.182953] | 0.013666 | 0.204696 | 0.592690 | 0.845920 | 0.349682 | 0.365506 |

## Table 3. Multi-Stage Progression (Dev CV → Dev Val → Retrospective Test* → Confirmatory A)
| model_id | target_name | dev_cv_mae | dev_val_mae_1500 | retro_test_mae_1500 | confirmatory_cohortA_mae_948 | confirmatory_cohortA_block_weighted_mae |
| --- | --- | --- | --- | --- | --- | --- |
| S4_opt_xgboost_ph_clean | ph_clean | 0.543265 | 0.518648 | 0.480112 | 0.543347 | 0.729054 |
| S6_D01_ph_clean | ph_clean | 0.570342 | 0.545519 | 0.488652 | 0.561949 | 0.762473 |
| S6_D05_moddrop15_ph_clean | ph_clean | N/A | 0.540521 | 0.503976 | 0.567045 | 0.778523 |
| S7_M03 | ph_clean | 0.579525 | 0.534672 | 0.470312 | 0.618444 | 0.770252 |
| S7_M05 | ph_clean | 0.576112 | 0.548034 | 0.488448 | 0.552206 | 0.757910 |
| S7_M05 | oc_pct_clean | 0.274693 | 0.248365 | 0.227998 | 0.294027 | 0.334727 |
| S6_D01_oc_pct_clean | oc_pct_clean | 0.275123 | 0.243548 | 0.228229 | 0.298750 | 0.337277 |
| S7_M03 | oc_pct_clean | 0.276484 | 0.244493 | 0.225146 | 0.302750 | 0.328902 |
| S1_ridge_oc_pct_clean | oc_pct_clean | 0.295738 | 0.274135 | 0.261733 | 0.324984 | 0.401415 |
| S5_A10_random_forest_oc_pct_clean | oc_pct_clean | 0.277044 | 0.256061 | 0.238250 | 0.330880 | 0.365506 |

_*Retrospective test (`n=1,500`) was exposed `2026-12-17` prior to Step 8 selection. `S1_ridge_oc_pct_clean` authoritative retrospective test MAE = **`0.2617333881241847`**._

## Table 4. Paired Comparisons & Holm-Bonferroni (`Cohort_A, 10,000` Sign-Flip Permutations)
| holm_family | comp_id | comparison_label | target_name | delta_mae_a_minus_b | ci_95_lower | ci_95_upper | raw_p_signflip | holm_adjusted_p | holm_adjusted_p_bw_perm | holm_adjusted_p_block_wilcoxon | decision_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Primary_Pooled4 | P1 | S4 Opt XGB vs S7 M03 (pH) | ph_clean | -0.075096 | -0.134560 | -0.005347 | 0.055594 | 0.222378 | 1.000000 | 0.935434 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P2 | S4 Opt XGB vs S6 D01 MLP (pH) | ph_clean | -0.018601 | -0.078786 | 0.039182 | 0.522748 | 1.000000 | 1.000000 | 0.935434 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P3 | S6 D01 MLP vs S7 M03 (OC) | oc_pct_clean | -0.003999 | -0.036922 | 0.026279 | 0.812919 | 1.000000 | 1.000000 | 0.935434 | Statistically Inconclusive (Cannot Reject H0) |
| Primary_Pooled4 | P4 | S6 D01 MLP vs S5 A10 RF (OC) | oc_pct_clean | -0.032130 | -0.096113 | 0.009091 | 0.141986 | 0.425957 | 0.383562 | 0.487125 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S1 | S1 Ridge vs S6 D01 MLP (OC) | oc_pct_clean | 0.026233 | -0.017263 | 0.078550 | 0.255274 | 0.765823 | 0.376762 | 0.957265 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S2a | S7 M05 vs S7 M03 (pH head) | ph_clean | -0.066238 | -0.166182 | 0.011650 | 0.172083 | 0.688331 | 1.000000 | 0.957265 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S2b | S7 M05 vs S7 M03 (OC head) | oc_pct_clean | -0.008723 | -0.045334 | 0.037890 | 0.665133 | 0.765823 | 1.000000 | 0.957265 | Statistically Inconclusive (Cannot Reject H0) |
| Secondary_Pooled4 | S3 | S6 D05 ModDrop15 vs S4 Opt XGB (pH) | ph_clean | 0.023697 | -0.028799 | 0.070732 | 0.375962 | 0.765823 | 0.614939 | 0.623573 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E1 | Exploratory: S7 M05 vs S6 D01 (OC) | oc_pct_clean | -0.004724 | -0.042122 | 0.035669 | 0.799120 | 1.000000 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E2 | Exploratory: S7 M05 vs S4 Opt XGB (pH) | ph_clean | 0.008858 | -0.104422 | 0.087315 | 0.859714 | 1.000000 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E3 | Exploratory: S7 M03 vs S5 A10 RF (OC) | oc_pct_clean | -0.028130 | -0.097818 | 0.013499 | 0.233677 | 0.701030 | 0.223978 | 0.726208 | Statistically Inconclusive (Cannot Reject H0) |
| Exploratory_Separate5 | E4 | Exploratory: S7 M05 vs S5 A10 RF (OC) | oc_pct_clean | -0.036853 | -0.075725 | -0.013844 | 0.002600 | 0.012999 | 0.191981 | 0.154359 | Statistically Significant (alpha=0.05) |
| Exploratory_Separate5 | E5 | Exploratory: S6 D05 ModDrop15 vs S7 M03 (pH) | ph_clean | -0.051399 | -0.098429 | 0.006418 | 0.113389 | 0.453555 | 1.000000 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |

## Table 5. Residual Spatial Autocorrelation (`Cohort_C, n=946` Land — Primary `k=6` NN)
| scale | target_name | model_id | n | moran_i | expected_i | z_normal_approx | perm_p_two_sided |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample_level | ph_clean | S4_opt_xgboost_ph_clean | 946 | 0.612710 | -0.001058 | 35.415983 | 0.001000 |
| block_centroid_level | ph_clean | S4_opt_xgboost_ph_clean | 57 | 0.159657 | -0.017857 | 2.592890 | 0.014000 |
| sample_level | ph_clean | S7_M05 | 946 | 0.562539 | -0.001058 | 32.520940 | 0.001000 |
| block_centroid_level | ph_clean | S7_M05 | 57 | 0.190104 | -0.017857 | 3.037606 | 0.004000 |
| sample_level | ph_clean | S6_D01_ph_clean | 946 | 0.617338 | -0.001058 | 35.683012 | 0.001000 |
| block_centroid_level | ph_clean | S6_D01_ph_clean | 57 | 0.241315 | -0.017857 | 3.785636 | 0.001000 |
| sample_level | ph_clean | S6_D05_moddrop15_ph_clean | 946 | 0.587649 | -0.001058 | 33.969886 | 0.001000 |
| block_centroid_level | ph_clean | S6_D05_moddrop15_ph_clean | 57 | 0.244248 | -0.017857 | 3.828473 | 0.001000 |
| sample_level | ph_clean | S7_M03 | 946 | 0.639167 | -0.001058 | 36.942566 | 0.001000 |
| block_centroid_level | ph_clean | S7_M03 | 57 | 0.250551 | -0.017857 | 3.920540 | 0.001000 |
| sample_level | oc_pct_clean | S7_M05 | 946 | 0.775911 | -0.001058 | 44.833075 | 0.001000 |
| block_centroid_level | oc_pct_clean | S7_M05 | 57 | 0.116331 | -0.017857 | 1.960032 | 0.034000 |
| sample_level | oc_pct_clean | S6_D01_oc_pct_clean | 946 | 0.757598 | -0.001058 | 43.776340 | 0.001000 |
| block_centroid_level | oc_pct_clean | S6_D01_oc_pct_clean | 57 | 0.109764 | -0.017857 | 1.864109 | 0.046000 |
| sample_level | oc_pct_clean | S7_M03 | 946 | 0.718191 | -0.001058 | 41.502483 | 0.001000 |
| block_centroid_level | oc_pct_clean | S7_M03 | 57 | 0.116686 | -0.017857 | 1.965226 | 0.039000 |
| sample_level | oc_pct_clean | S1_ridge_oc_pct_clean | 946 | 0.775605 | -0.001058 | 44.815404 | 0.001000 |
| block_centroid_level | oc_pct_clean | S1_ridge_oc_pct_clean | 57 | 0.164384 | -0.017857 | 2.661924 | 0.011000 |
| sample_level | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 946 | 0.808619 | -0.001058 | 46.720413 | 0.001000 |
| block_centroid_level | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 57 | 0.174100 | -0.017857 | 2.803843 | 0.011000 |

## Table 6. Alternative Spatial Weight Sensitivity (`Cohort_C` Block-Centroid `k=8` Inverse Distance)
| weights_spec | target_name | model_id | n | moran_i | perm_p_two_sided |
| --- | --- | --- | --- | --- | --- |
| EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S4_opt_xgboost_ph_clean | 57 | 0.345866 | 0.116000 |
| EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S7_M05 | 57 | 0.362555 | 0.097000 |
| EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S6_D01_ph_clean | 57 | 0.348715 | 0.117000 |
| EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S6_D05_moddrop15_ph_clean | 57 | 0.325194 | 0.122000 |
| EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | ph_clean | S7_M03 | 57 | 0.361993 | 0.096000 |
| EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S7_M05 | 57 | 0.159971 | 0.261000 |
| EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S6_D01_oc_pct_clean | 57 | 0.090633 | 0.401000 |
| EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S7_M03 | 57 | 0.117185 | 0.367000 |
| EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S1_ridge_oc_pct_clean | 57 | 0.090531 | 0.338000 |
| EPSG:7755 block-centroid k=8 inverse-distance (km) [Supplementary] | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 57 | 0.173723 | 0.253000 |
