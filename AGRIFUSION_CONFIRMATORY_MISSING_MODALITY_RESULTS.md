# AgriFusion Phase 7 Step 4 — Missing-Modality, Zero-Imputation & Distribution-Shift Results

## 1. Modality Combinations Present in Cohort A (`n=948`)
| modality_combination | n | land_n |
| --- | --- | --- |
| Complete_All_5 | 919 | 919 |
| No-LS | 1 | 1 |
| No-LS+No-Wx | 1 | 0 |
| No-S1 | 13 | 13 |
| No-S2 | 13 | 13 |
| No-Wx | 1 | 0 |

## 2. Complete vs Missing-Modality, Zero-Imputation (`873`), & Extreme OOD (`|z| > 5`, `n=180`) Performance
| cohort_id | target_name | model_id | n_samples | mae | rmse | r2 | mean_bias_pred_minus_true |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cohort_B | oc_pct_clean | S7_M05 | 919 | 0.296525 | 0.548851 | 0.159986 | -0.066235 |
| Cohort_B | oc_pct_clean | S6_D01_oc_pct_clean | 919 | 0.302576 | 0.537014 | 0.195830 | -0.047693 |
| Cohort_B | oc_pct_clean | S7_M03 | 919 | 0.305894 | 0.530188 | 0.216143 | -0.084665 |
| Cohort_B | oc_pct_clean | S1_ridge_oc_pct_clean | 919 | 0.325195 | 0.568717 | 0.098077 | -0.007222 |
| Cohort_B | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 919 | 0.332474 | 0.568197 | 0.099725 | 0.007455 |
| Cohort_E_incomplete_mod_all | oc_pct_clean | S6_D01_oc_pct_clean | 29 | 0.177523 | 0.229280 | -0.313356 | 0.116729 |
| Cohort_E_incomplete_mod_all | oc_pct_clean | S7_M03 | 29 | 0.203108 | 0.262477 | -0.721203 | 0.138853 |
| Cohort_E_incomplete_mod_all | oc_pct_clean | S7_M05 | 29 | 0.214859 | 0.251118 | -0.575453 | 0.176064 |
| Cohort_E_incomplete_mod_all | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 29 | 0.280351 | 0.341526 | -1.914059 | 0.210497 |
| Cohort_E_incomplete_mod_all | oc_pct_clean | S1_ridge_oc_pct_clean | 29 | 0.318271 | 0.410810 | -3.216297 | 0.232370 |
| Cohort_E_incomplete_mod_land | oc_pct_clean | S6_D01_oc_pct_clean | 27 | 0.160428 | 0.208831 | -0.078398 | 0.095130 |
| Cohort_E_incomplete_mod_land | oc_pct_clean | S7_M03 | 27 | 0.192425 | 0.253977 | -0.595070 | 0.123410 |
| Cohort_E_incomplete_mod_land | oc_pct_clean | S7_M05 | 27 | 0.206755 | 0.243144 | -0.461908 | 0.165086 |
| Cohort_E_incomplete_mod_land | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 27 | 0.277345 | 0.342267 | -1.896812 | 0.202316 |
| Cohort_E_incomplete_mod_land | oc_pct_clean | S1_ridge_oc_pct_clean | 27 | 0.281442 | 0.344091 | -1.927772 | 0.281334 |
| Cohort_E_zero_imp_126_land | oc_pct_clean | S7_M05 | 873 | 0.269292 | 0.465523 | 0.223534 | -0.049312 |
| Cohort_E_zero_imp_126_land | oc_pct_clean | S6_D01_oc_pct_clean | 873 | 0.279989 | 0.460492 | 0.240225 | -0.027906 |
| Cohort_E_zero_imp_126_land | oc_pct_clean | S7_M03 | 873 | 0.282016 | 0.442517 | 0.298381 | -0.064342 |
| Cohort_E_zero_imp_126_land | oc_pct_clean | S1_ridge_oc_pct_clean | 873 | 0.301003 | 0.493921 | 0.125912 | 0.015532 |
| Cohort_E_zero_imp_126_land | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 873 | 0.308459 | 0.499823 | 0.104897 | 0.025399 |
| OOD_any_exceedance_land | oc_pct_clean | S6_D01_oc_pct_clean | 84 | 0.314315 | 0.521843 | 0.330124 | -0.098625 |
| OOD_any_exceedance_land | oc_pct_clean | S7_M05 | 84 | 0.338412 | 0.561501 | 0.224441 | -0.168012 |
| OOD_any_exceedance_land | oc_pct_clean | S7_M03 | 84 | 0.349376 | 0.515852 | 0.345418 | -0.188500 |
| OOD_any_exceedance_land | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 84 | 0.372256 | 0.571088 | 0.197732 | -0.038902 |
| OOD_any_exceedance_land | oc_pct_clean | S1_ridge_oc_pct_clean | 84 | 0.442872 | 0.680663 | -0.139668 | -0.116665 |
| OOD_in_range_land | oc_pct_clean | S7_M05 | 862 | 0.289631 | 0.540634 | 0.148414 | -0.049072 |
| OOD_in_range_land | oc_pct_clean | S6_D01_oc_pct_clean | 862 | 0.296979 | 0.531302 | 0.177558 | -0.038256 |
| OOD_in_range_land | oc_pct_clean | S7_M03 | 862 | 0.298102 | 0.525144 | 0.196514 | -0.068029 |
| OOD_in_range_land | oc_pct_clean | S1_ridge_oc_pct_clean | 862 | 0.312358 | 0.550806 | 0.116067 | 0.012482 |
| OOD_in_range_land | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 862 | 0.326871 | 0.562214 | 0.079075 | 0.018076 |
| OOD_z_gt5_land | oc_pct_clean | S6_D01_oc_pct_clean | 180 | 0.259606 | 0.479109 | 0.160524 | -0.071927 |
| OOD_z_gt5_land | oc_pct_clean | S7_M05 | 180 | 0.276370 | 0.500394 | 0.084278 | -0.069049 |
| OOD_z_gt5_land | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 180 | 0.293483 | 0.502367 | 0.077040 | -0.010768 |
| OOD_z_gt5_land | oc_pct_clean | S7_M03 | 180 | 0.314761 | 0.505110 | 0.066935 | -0.135954 |
| OOD_z_gt5_land | oc_pct_clean | S1_ridge_oc_pct_clean | 180 | 0.399374 | 0.602131 | -0.325937 | 0.047446 |
| OOD_z_le5_land | oc_pct_clean | S7_M05 | 766 | 0.298097 | 0.551952 | 0.161382 | -0.057420 |
| OOD_z_le5_land | oc_pct_clean | S7_M03 | 766 | 0.299811 | 0.528740 | 0.230435 | -0.065279 |
| OOD_z_le5_land | oc_pct_clean | S1_ridge_oc_pct_clean | 766 | 0.306222 | 0.554093 | 0.154866 | -0.009897 |
| OOD_z_le5_land | oc_pct_clean | S6_D01_oc_pct_clean | 766 | 0.307662 | 0.541832 | 0.191852 | -0.036964 |
| OOD_z_le5_land | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 766 | 0.339694 | 0.576332 | 0.085663 | 0.018606 |
| Cohort_B | ph_clean | S4_opt_xgboost_ph_clean | 919 | 0.541085 | 0.677682 | 0.608926 | -0.016836 |
| Cohort_B | ph_clean | S7_M05 | 919 | 0.545266 | 0.712989 | 0.567115 | -0.107422 |
| Cohort_B | ph_clean | S6_D01_ph_clean | 919 | 0.554839 | 0.716701 | 0.562596 | 0.082082 |
| Cohort_B | ph_clean | S6_D05_moddrop15_ph_clean | 919 | 0.561483 | 0.719440 | 0.559246 | -0.026798 |
| Cohort_B | ph_clean | S7_M03 | 919 | 0.609992 | 0.784767 | 0.475569 | -0.028482 |
| Cohort_E_incomplete_mod_all | ph_clean | S4_opt_xgboost_ph_clean | 29 | 0.615037 | 0.715432 | -0.636055 | -0.555342 |
| Cohort_E_incomplete_mod_all | ph_clean | S6_D05_moddrop15_ph_clean | 29 | 0.743285 | 0.856760 | -1.346277 | -0.708752 |
| Cohort_E_incomplete_mod_all | ph_clean | S7_M05 | 29 | 0.772132 | 0.884667 | -1.501617 | -0.724567 |
| Cohort_E_incomplete_mod_all | ph_clean | S6_D01_ph_clean | 29 | 0.787264 | 0.928172 | -1.753704 | -0.724980 |
| Cohort_E_incomplete_mod_all | ph_clean | S7_M03 | 29 | 0.886263 | 1.092939 | -2.818143 | -0.792709 |
| Cohort_E_incomplete_mod_land | ph_clean | S4_opt_xgboost_ph_clean | 27 | 0.598247 | 0.699629 | -0.618878 | -0.572445 |
| Cohort_E_incomplete_mod_land | ph_clean | S6_D05_moddrop15_ph_clean | 27 | 0.725869 | 0.825260 | -1.252474 | -0.688778 |
| Cohort_E_incomplete_mod_land | ph_clean | S7_M05 | 27 | 0.728680 | 0.818739 | -1.217018 | -0.677592 |
| Cohort_E_incomplete_mod_land | ph_clean | S6_D01_ph_clean | 27 | 0.771599 | 0.907170 | -1.721797 | -0.704702 |
| Cohort_E_incomplete_mod_land | ph_clean | S7_M03 | 27 | 0.829014 | 1.023512 | -2.464691 | -0.728529 |
| Cohort_E_zero_imp_126_land | ph_clean | S4_opt_xgboost_ph_clean | 873 | 0.535405 | 0.672141 | 0.611503 | -0.011773 |
| Cohort_E_zero_imp_126_land | ph_clean | S7_M05 | 873 | 0.540509 | 0.707409 | 0.569664 | -0.107320 |
| Cohort_E_zero_imp_126_land | ph_clean | S6_D01_ph_clean | 873 | 0.545551 | 0.710806 | 0.565522 | 0.079515 |
| Cohort_E_zero_imp_126_land | ph_clean | S6_D05_moddrop15_ph_clean | 873 | 0.561651 | 0.721706 | 0.552094 | -0.027200 |
| Cohort_E_zero_imp_126_land | ph_clean | S7_M03 | 873 | 0.617481 | 0.793145 | 0.459032 | -0.029013 |
| OOD_any_exceedance_land | ph_clean | S7_M05 | 84 | 0.555421 | 0.694794 | 0.408487 | -0.066768 |
| OOD_any_exceedance_land | ph_clean | S6_D01_ph_clean | 84 | 0.571537 | 0.720491 | 0.363923 | -0.056400 |
| OOD_any_exceedance_land | ph_clean | S6_D05_moddrop15_ph_clean | 84 | 0.577756 | 0.716768 | 0.370480 | -0.118338 |
| OOD_any_exceedance_land | ph_clean | S7_M03 | 84 | 0.595909 | 0.710911 | 0.380726 | -0.034756 |
| OOD_any_exceedance_land | ph_clean | S4_opt_xgboost_ph_clean | 84 | 0.701775 | 0.835356 | 0.144942 | -0.316816 |
| OOD_in_range_land | ph_clean | S4_opt_xgboost_ph_clean | 862 | 0.527217 | 0.661024 | 0.624809 | -0.005007 |
| OOD_in_range_land | ph_clean | S7_M05 | 862 | 0.550021 | 0.718278 | 0.557001 | -0.129243 |
| OOD_in_range_land | ph_clean | S6_D01_ph_clean | 862 | 0.560001 | 0.723061 | 0.551081 | 0.070933 |
| OOD_in_range_land | ph_clean | S6_D05_moddrop15_ph_clean | 862 | 0.565046 | 0.723248 | 0.550848 | -0.038613 |
| OOD_in_range_land | ph_clean | S7_M03 | 862 | 0.618225 | 0.800091 | 0.450336 | -0.049798 |
| OOD_z_gt5_land | ph_clean | S7_M05 | 180 | 0.455710 | 0.599595 | 0.628220 | -0.138314 |
| OOD_z_gt5_land | ph_clean | S6_D05_moddrop15_ph_clean | 180 | 0.526989 | 0.668055 | 0.538476 | 0.020477 |
| OOD_z_gt5_land | ph_clean | S6_D01_ph_clean | 180 | 0.541426 | 0.675382 | 0.528296 | 0.128029 |
| OOD_z_gt5_land | ph_clean | S7_M03 | 180 | 0.606179 | 0.755805 | 0.409269 | 0.109707 |
| OOD_z_gt5_land | ph_clean | S4_opt_xgboost_ph_clean | 180 | 0.634486 | 0.750849 | 0.416991 | 0.003934 |
| OOD_z_le5_land | ph_clean | S4_opt_xgboost_ph_clean | 766 | 0.521152 | 0.660119 | 0.623699 | -0.041301 |
| OOD_z_le5_land | ph_clean | S6_D01_ph_clean | 766 | 0.565631 | 0.733538 | 0.535339 | 0.043553 |
| OOD_z_le5_land | ph_clean | S7_M05 | 766 | 0.572775 | 0.740971 | 0.525875 | -0.120260 |
| OOD_z_le5_land | ph_clean | S6_D05_moddrop15_ph_clean | 766 | 0.575383 | 0.734922 | 0.533585 | -0.061241 |
| OOD_z_le5_land | ph_clean | S7_M03 | 766 | 0.618609 | 0.800975 | 0.445976 | -0.085630 |

## 3. Genuine Outage & Extrapolation Findings
- **Modality Dropout Advantage on Real Satellite Missingness (`n=27` Land Incomplete):** On terrestrial sites missing `>=1` satellite modality (`No-S1: 13`, `No-S2: 13`, `No-LS: 1`), `S6_D05_moddrop15_ph_clean` (`MAE=0.725869`) and `S7_M05` (`MAE=0.728680`) substantially outperformed identical non-dropout architecture `S7_M03` (`MAE=0.829014`) on Soil pH — confirming Step 6/7 synthetic outage conclusions under genuine missing imagery.
- **Linear Ridge OOD Collapse (`|z| > 5`, `n=180` Land):** On extreme OOD samples, `S1_ridge_oc_pct_clean` degraded to **`R² = -0.325937`** (`MAE = 0.399374`) and produced the only 2 physically implausible negative predictions (`< 0.0%` OC, `1` land OOD + `1` offshore artifact), whereas `S6_D01_oc_pct_clean` (`MAE = 0.259606`, `R² = +0.160524`) and `S7_M05` (`MAE = 0.276370`) remained stable.