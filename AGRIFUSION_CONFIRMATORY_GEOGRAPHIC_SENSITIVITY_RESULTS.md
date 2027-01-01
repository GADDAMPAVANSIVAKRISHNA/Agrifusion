# AgriFusion Phase 7 Step 4 — Geographic, Block-Weighting & State Sensitivity Results

## 1. Cohort A vs Land Cohort C, Top-3 Dominant Blocks (`471/948 = 49.68%`), & Offshore Artifacts (`n=2`)
| cohort_id | target_name | model_id | n_samples | n_blocks | mae | rmse | r2 | block_weighted_mae | block_weighted_rmse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cohort_A | oc_pct_clean | S1_ridge_oc_pct_clean | 948 | 59 | 0.324984 | 0.564542 | 0.093814 | 0.401415 | 0.429907 |
| Cohort_C | oc_pct_clean | S1_ridge_oc_pct_clean | 946 | 57 | 0.323947 | 0.563549 | 0.097719 | 0.386887 | 0.416379 |
| Cohort_C_outside_top3_blocks | oc_pct_clean | S1_ridge_oc_pct_clean | 475 | 54 | 0.465092 | 0.758403 | 0.110997 | 0.397573 | 0.425883 |
| Cohort_C_top3_blocks | oc_pct_clean | S1_ridge_oc_pct_clean | 471 | 3 | 0.181603 | 0.240439 | -0.084719 | 0.194537 | 0.245305 |
| Offshore_excluded_points | oc_pct_clean | S1_ridge_oc_pct_clean | 2 | 2 | 0.815461 | 0.921254 | -123.695485 | 0.815461 | 0.815461 |
| Cohort_A | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 948 | 59 | 0.330880 | 0.562619 | 0.099977 | 0.365506 | 0.389005 |
| Cohort_C | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 946 | 57 | 0.330901 | 0.563007 | 0.099452 | 0.367070 | 0.391393 |
| Cohort_C_outside_top3_blocks | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 475 | 54 | 0.504616 | 0.765681 | 0.093853 | 0.378479 | 0.401030 |
| Cohort_C_top3_blocks | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 471 | 3 | 0.155711 | 0.213073 | 0.148153 | 0.161697 | 0.217932 |
| Offshore_excluded_points | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 2 | 2 | 0.320939 | 0.331373 | -15.133401 | 0.320939 | 0.320939 |
| Cohort_A | oc_pct_clean | S6_D01_oc_pct_clean | 948 | 59 | 0.298750 | 0.530255 | 0.200545 | 0.337277 | 0.364027 |
| Cohort_C | oc_pct_clean | S6_D01_oc_pct_clean | 946 | 57 | 0.298519 | 0.530469 | 0.200535 | 0.334784 | 0.362474 |
| Cohort_C_outside_top3_blocks | oc_pct_clean | S6_D01_oc_pct_clean | 475 | 54 | 0.432076 | 0.713941 | 0.212180 | 0.344245 | 0.369777 |
| Cohort_C_top3_blocks | oc_pct_clean | S6_D01_oc_pct_clean | 471 | 3 | 0.163826 | 0.226153 | 0.040357 | 0.164499 | 0.231010 |
| Offshore_excluded_points | oc_pct_clean | S6_D01_oc_pct_clean | 2 | 2 | 0.408304 | 0.416556 | -24.494028 | 0.408304 | 0.408304 |
| Cohort_A | oc_pct_clean | S7_M03 | 948 | 59 | 0.302750 | 0.524030 | 0.219204 | 0.328902 | 0.361672 |
| Cohort_C | oc_pct_clean | S7_M03 | 946 | 57 | 0.302655 | 0.524326 | 0.218946 | 0.328255 | 0.362175 |
| Cohort_C_outside_top3_blocks | oc_pct_clean | S7_M03 | 475 | 54 | 0.429854 | 0.700201 | 0.242212 | 0.336277 | 0.368678 |
| Cohort_C_top3_blocks | oc_pct_clean | S7_M03 | 471 | 3 | 0.174377 | 0.240260 | -0.083099 | 0.183866 | 0.245130 |
| Offshore_excluded_points | oc_pct_clean | S7_M03 | 2 | 2 | 0.347334 | 0.357991 | -17.829385 | 0.347334 | 0.347334 |
| Cohort_A | oc_pct_clean | S7_M05 | 948 | 59 | 0.294027 | 0.542173 | 0.164203 | 0.334727 | 0.361320 |
| Cohort_C | oc_pct_clean | S7_M05 | 946 | 57 | 0.293963 | 0.542520 | 0.163801 | 0.335095 | 0.362620 |
| Cohort_C_outside_top3_blocks | oc_pct_clean | S7_M05 | 475 | 54 | 0.441490 | 0.738329 | 0.157437 | 0.345444 | 0.371201 |
| Cohort_C_top3_blocks | oc_pct_clean | S7_M05 | 471 | 3 | 0.145182 | 0.203459 | 0.223285 | 0.148809 | 0.208163 |
| Offshore_excluded_points | oc_pct_clean | S7_M05 | 2 | 2 | 0.324266 | 0.340975 | -16.081981 | 0.324266 | 0.324266 |
| Cohort_A | ph_clean | S4_opt_xgboost_ph_clean | 948 | 59 | 0.543347 | 0.678868 | 0.601907 | 0.729054 | 0.777808 |
| Cohort_C | ph_clean | S4_opt_xgboost_ph_clean | 946 | 57 | 0.542717 | 0.678318 | 0.603048 | 0.725101 | 0.775566 |
| Cohort_C_outside_top3_blocks | ph_clean | S4_opt_xgboost_ph_clean | 475 | 54 | 0.632399 | 0.794779 | 0.378536 | 0.738878 | 0.788190 |
| Cohort_C_top3_blocks | ph_clean | S4_opt_xgboost_ph_clean | 471 | 3 | 0.452273 | 0.535818 | 0.737380 | 0.477131 | 0.548333 |
| Offshore_excluded_points | ph_clean | S4_opt_xgboost_ph_clean | 2 | 2 | 0.841704 | 0.902077 | -1.116915 | 0.841704 | 0.841704 |
| Cohort_A | ph_clean | S6_D01_ph_clean | 948 | 59 | 0.561949 | 0.724086 | 0.547109 | 0.762473 | 0.817741 |
| Cohort_C | ph_clean | S6_D01_ph_clean | 946 | 57 | 0.561025 | 0.722833 | 0.549238 | 0.754184 | 0.811390 |
| Cohort_C_outside_top3_blocks | ph_clean | S6_D01_ph_clean | 475 | 54 | 0.666250 | 0.845895 | 0.296028 | 0.769871 | 0.824303 |
| Cohort_C_top3_blocks | ph_clean | S6_D01_ph_clean | 471 | 3 | 0.454907 | 0.572537 | 0.700152 | 0.471806 | 0.578963 |
| Offshore_excluded_points | ph_clean | S6_D01_ph_clean | 2 | 2 | 0.998733 | 1.175529 | -2.594869 | 0.998733 | 0.998733 |
| Cohort_A | ph_clean | S6_D05_moddrop15_ph_clean | 948 | 59 | 0.567045 | 0.724027 | 0.547182 | 0.778523 | 0.841150 |
| Cohort_C | ph_clean | S6_D05_moddrop15_ph_clean | 946 | 57 | 0.566175 | 0.722675 | 0.549435 | 0.771510 | 0.836334 |
| Cohort_C_outside_top3_blocks | ph_clean | S6_D05_moddrop15_ph_clean | 475 | 54 | 0.652495 | 0.830575 | 0.321295 | 0.786513 | 0.849037 |
| Cohort_C_top3_blocks | ph_clean | S6_D05_moddrop15_ph_clean | 471 | 3 | 0.479122 | 0.594341 | 0.676879 | 0.501459 | 0.607684 |
| Offshore_excluded_points | ph_clean | S6_D05_moddrop15_ph_clean | 2 | 2 | 0.978402 | 1.203882 | -2.770377 | 0.978402 | 0.978402 |
| Cohort_A | ph_clean | S7_M03 | 948 | 59 | 0.618444 | 0.795965 | 0.452730 | 0.770252 | 0.833845 |
| Cohort_C | ph_clean | S7_M03 | 946 | 57 | 0.616243 | 0.792579 | 0.458054 | 0.739063 | 0.804888 |
| Cohort_C_outside_top3_blocks | ph_clean | S7_M03 | 475 | 54 | 0.671425 | 0.869576 | 0.256060 | 0.747520 | 0.809554 |
| Cohort_C_top3_blocks | ph_clean | S7_M03 | 471 | 3 | 0.560593 | 0.706478 | 0.543446 | 0.586851 | 0.720909 |
| Offshore_excluded_points | ph_clean | S7_M03 | 2 | 2 | 1.659130 | 1.782744 | -7.267890 | 1.659130 | 1.659130 |
| Cohort_A | ph_clean | S7_M05 | 948 | 59 | 0.552206 | 0.718849 | 0.553637 | 0.757910 | 0.815413 |
| Cohort_C | ph_clean | S7_M05 | 946 | 57 | 0.550501 | 0.716223 | 0.557444 | 0.736828 | 0.796349 |
| Cohort_C_outside_top3_blocks | ph_clean | S7_M05 | 475 | 54 | 0.640474 | 0.837280 | 0.310294 | 0.752715 | 0.809788 |
| Cohort_C_top3_blocks | ph_clean | S7_M05 | 471 | 3 | 0.459764 | 0.568610 | 0.704251 | 0.450859 | 0.554444 |
| Offshore_excluded_points | ph_clean | S7_M05 | 2 | 2 | 1.358734 | 1.516157 | -4.980055 | 1.358734 | 1.358734 |

## 2. Structural Concentration Disclosure
- Three single `50 km` spatial blocks (`ind7755_50km_101_83`, `ind7755_50km_74_80`, `ind7755_50km_97_87`) account for **`471/948` (`49.68%`)** of Cohort A (`471/946 = 49.79%` of Land Cohort C).
- Sample-weighted metrics heavily reflect those 3 clustered blocks (`S4` pH MAE `0.4523` inside top-3 vs `0.6324` across the `54` remaining blocks; `S7_M05` OC MAE `0.1452` inside top-3 vs `0.4415` across the `54` remaining blocks).
- Equal-spatial-block weighting removes this 3-block density dominance: equal-block-weighted pH MAE rises ~`0.19` units across all models (`0.7251`–`0.7715` across `57` Land blocks) and equal-block-weighted OC MAE rises ~`0.03–0.06` pp (`0.3283` `S7_M03` to `0.3869` `S1_ridge`). **Confirmatory results do not establish uniform nationwide generalization across India**; formal spatial bootstrap confidence intervals and Moran's I remain reserved for Phase 7 Step 5.

## 3. Descriptive State-Wise Breakdown (Primary Models — Reference Only)
> **Caution:** Single-sample or very small states (`Sikkim n=1`, `Bihar n=4`, `Jammu & Kashmir n=4`, `Arunachal Pradesh n=5`, `Assam n=5`, `Karnataka n=9`) cannot support standalone reliability claims.
### Soil pH (`S4_opt_xgboost_ph_clean`, Cohort A `n=948`)
| state_name | n_valid | n_blocks | mae | rmse | r2 | mean_bias_pred_minus_true |
| --- | --- | --- | --- | --- | --- | --- |
| Madhya Pradesh | 189 | 1 | 0.366734 | 0.445111 | -0.777802 | -0.123592 |
| Meghalaya | 168 | 1 | 0.413643 | 0.485111 | -0.324931 | -0.165054 |
| West Bengal | 121 | 5 | 0.659927 | 0.732320 | -2.272488 | 0.594587 |
| Andaman And Nicobar Islands | 77 | 5 | 0.576714 | 0.712258 | -0.803142 | -0.337660 |
| Gujarat | 58 | 2 | 0.502215 | 0.608315 | -0.340647 | 0.112488 |
| Himachal Pradesh | 53 | 4 | 1.029255 | 1.129691 | -0.930549 | 0.059095 |
| Rajasthan | 44 | 5 | 0.313762 | 0.406936 | -1.432603 | -0.290990 |
| Odisha | 43 | 10 | 1.089598 | 1.209215 | -2.658423 | 0.855156 |
| Maharashtra | 42 | 3 | 0.416601 | 0.550229 | -0.225716 | -0.317700 |
| Punjab | 41 | 3 | 0.444693 | 0.560375 | 0.116247 | -0.236261 |
| Tamil Nadu | 28 | 4 | 0.953365 | 1.095825 | -0.015336 | -0.916419 |
| Mizoram | 28 | 1 | 0.276277 | 0.317407 | -1.967135 | 0.232238 |
| Andhra Pradesh | 16 | 5 | 0.565205 | 0.662817 | -0.069803 | -0.305335 |
| Uttarakhand | 12 | 2 | 0.791976 | 0.806081 | -10.154779 | -0.669045 |
| Karnataka | 9 | 2 | 0.510049 | 0.591610 | -5.718052 | 0.510049 |
| Arunachal Pradesh | 5 | 3 | 0.770243 | 0.804060 | -5.796803 | -0.770243 |
| Assam | 5 | 1 | 0.497615 | 0.552378 | -1.923067 | 0.115296 |
| Jammu And Kashmir | 4 | 1 | 0.970988 | 1.091225 | -9.584648 | -0.970988 |
| Bihar | 4 | 3 | 0.909063 | 1.311347 | -5.356282 | -0.731716 |
| Sikkim | 1 | 1 | 0.536730 | 0.536730 | N/A | 0.536730 |

### Organic Carbon (`S7_M05`, Cohort A `n=948`)
| state_name | n_valid | n_blocks | mae | rmse | r2 | mean_bias_pred_minus_true |
| --- | --- | --- | --- | --- | --- | --- |
| Madhya Pradesh | 189 | 1 | 0.137259 | 0.170875 | -0.327404 | -0.064072 |
| Meghalaya | 168 | 1 | 0.133213 | 0.179417 | -0.103167 | 0.007964 |
| West Bengal | 121 | 5 | 0.180344 | 0.259029 | -0.526093 | 0.019538 |
| Andaman And Nicobar Islands | 77 | 5 | 0.368424 | 0.412885 | -12.987185 | 0.368424 |
| Gujarat | 58 | 2 | 0.146582 | 0.188185 | -0.082840 | -0.008907 |
| Himachal Pradesh | 53 | 4 | 0.470431 | 0.613796 | -0.694738 | -0.425684 |
| Rajasthan | 44 | 5 | 0.117344 | 0.152818 | -5.759099 | 0.109922 |
| Odisha | 43 | 10 | 0.239526 | 0.289580 | -0.347638 | 0.036317 |
| Maharashtra | 42 | 3 | 1.866666 | 2.148021 | -2.423330 | -1.852240 |
| Punjab | 41 | 3 | 0.248118 | 0.282033 | -1.950045 | -0.237585 |
| Tamil Nadu | 28 | 4 | 0.367533 | 0.398812 | -17.025137 | 0.367533 |
| Mizoram | 28 | 1 | 0.470229 | 0.488102 | -17.046663 | 0.470229 |
| Andhra Pradesh | 16 | 5 | 0.389457 | 0.505921 | -0.304956 | -0.046092 |
| Uttarakhand | 12 | 2 | 0.356719 | 0.368947 | -2.670770 | 0.326592 |
| Karnataka | 9 | 2 | 0.119929 | 0.152632 | -0.474457 | -0.113427 |
| Arunachal Pradesh | 5 | 3 | 0.511886 | 0.583722 | -1.486063 | 0.260706 |
| Assam | 5 | 1 | 0.136166 | 0.180221 | -0.304190 | 0.059788 |
| Jammu And Kashmir | 4 | 1 | 0.453305 | 0.468324 | -16.312493 | 0.453305 |
| Bihar | 4 | 3 | 0.263572 | 0.327511 | -16.512354 | 0.263572 |
| Sikkim | 1 | 1 | 1.598678 | 1.598678 | N/A | -1.598678 |