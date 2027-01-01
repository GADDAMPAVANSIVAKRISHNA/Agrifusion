# AgriFusion Phase 7 Step 5 — Distribution-Shift, Missing-Modality & Environmental Strata Statistics

All environmental slope, elevation, temperature, and precipitation bins are descriptive `[Exploratory]` diagnostics. Zero sites were removed for poor performance and zero nationwide representativeness claims are made.

## 1. Soil pH Across Cohorts, OOD Flags, Modality & Terrain/Weather Strata
| stratum | model_id | n_samples | n_blocks | mae | rmse | r2 | mean_bias_pred_minus_true |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All Eligible (Cohort A, 948) | S4_opt_xgboost_ph_clean | 948 | 59 | 0.543347 | 0.678868 | 0.601907 | -0.033310 |
| All Eligible (Cohort A, 948) | S7_M05 | 948 | 59 | 0.552206 | 0.718849 | 0.553637 | -0.126301 |
| All Eligible (Cohort A, 948) | S6_D01_ph_clean | 948 | 59 | 0.561949 | 0.724086 | 0.547109 | 0.057394 |
| All Eligible (Cohort A, 948) | S6_D05_moddrop15_ph_clean | 948 | 59 | 0.567045 | 0.724027 | 0.547182 | -0.047660 |
| All Eligible (Cohort A, 948) | S7_M03 | 948 | 59 | 0.618444 | 0.795965 | 0.452730 | -0.051860 |
| Valid Land (Cohort C, 946) | S4_opt_xgboost_ph_clean | 946 | 57 | 0.542717 | 0.678318 | 0.603048 | -0.032694 |
| Valid Land (Cohort C, 946) | S7_M05 | 946 | 57 | 0.550501 | 0.716223 | 0.557444 | -0.123696 |
| Valid Land (Cohort C, 946) | S6_D01_ph_clean | 946 | 57 | 0.561025 | 0.722833 | 0.549238 | 0.059626 |
| Valid Land (Cohort C, 946) | S6_D05_moddrop15_ph_clean | 946 | 57 | 0.566175 | 0.722675 | 0.549435 | -0.045692 |
| Valid Land (Cohort C, 946) | S7_M03 | 946 | 57 | 0.616243 | 0.792579 | 0.458054 | -0.048462 |
| Complete 5-Mod (Cohort B, 919) | S4_opt_xgboost_ph_clean | 919 | 56 | 0.541085 | 0.677682 | 0.608926 | -0.016836 |
| Complete 5-Mod (Cohort B, 919) | S7_M05 | 919 | 56 | 0.545266 | 0.712989 | 0.567115 | -0.107422 |
| Complete 5-Mod (Cohort B, 919) | S6_D01_ph_clean | 919 | 56 | 0.554839 | 0.716701 | 0.562596 | 0.082082 |
| Complete 5-Mod (Cohort B, 919) | S6_D05_moddrop15_ph_clean | 919 | 56 | 0.561483 | 0.719440 | 0.559246 | -0.026798 |
| Complete 5-Mod (Cohort B, 919) | S7_M03 | 919 | 56 | 0.609992 | 0.784767 | 0.475569 | -0.028482 |
| Complete Raw 126 Land (Cohort E, 873) | S4_opt_xgboost_ph_clean | 873 | 55 | 0.535405 | 0.672141 | 0.611503 | -0.011773 |
| Complete Raw 126 Land (Cohort E, 873) | S7_M05 | 873 | 55 | 0.540509 | 0.707409 | 0.569664 | -0.107320 |
| Complete Raw 126 Land (Cohort E, 873) | S6_D01_ph_clean | 873 | 55 | 0.545551 | 0.710806 | 0.565522 | 0.079515 |
| Complete Raw 126 Land (Cohort E, 873) | S6_D05_moddrop15_ph_clean | 873 | 55 | 0.561651 | 0.721706 | 0.552094 | -0.027200 |
| Complete Raw 126 Land (Cohort E, 873) | S7_M03 | 873 | 55 | 0.617481 | 0.793145 | 0.459032 | -0.029013 |
| Incomplete Sat Land (n=27) | S4_opt_xgboost_ph_clean | 27 | 5 | 0.598247 | 0.699629 | -0.618878 | -0.572445 |
| Incomplete Sat Land (n=27) | S7_M05 | 27 | 5 | 0.728680 | 0.818739 | -1.217018 | -0.677592 |
| Incomplete Sat Land (n=27) | S6_D01_ph_clean | 27 | 5 | 0.771599 | 0.907170 | -1.721797 | -0.704702 |
| Incomplete Sat Land (n=27) | S6_D05_moddrop15_ph_clean | 27 | 5 | 0.725869 | 0.825260 | -1.252474 | -0.688778 |
| Incomplete Sat Land (n=27) | S7_M03 | 27 | 5 | 0.829014 | 1.023512 | -2.464691 | -0.728529 |
| OOD Any Range Exceedance Land (n=84) | S4_opt_xgboost_ph_clean | 84 | 11 | 0.701775 | 0.835356 | 0.144942 | -0.316816 |
| OOD Any Range Exceedance Land (n=84) | S7_M05 | 84 | 11 | 0.555421 | 0.694794 | 0.408487 | -0.066768 |
| OOD Any Range Exceedance Land (n=84) | S6_D01_ph_clean | 84 | 11 | 0.571537 | 0.720491 | 0.363923 | -0.056400 |
| OOD Any Range Exceedance Land (n=84) | S6_D05_moddrop15_ph_clean | 84 | 11 | 0.577756 | 0.716768 | 0.370480 | -0.118338 |
| OOD Any Range Exceedance Land (n=84) | S7_M03 | 84 | 11 | 0.595909 | 0.710911 | 0.380726 | -0.034756 |
| OOD Within Range Land (n=862) | S4_opt_xgboost_ph_clean | 862 | 52 | 0.527217 | 0.661024 | 0.624809 | -0.005007 |
| OOD Within Range Land (n=862) | S7_M05 | 862 | 52 | 0.550021 | 0.718278 | 0.557001 | -0.129243 |
| OOD Within Range Land (n=862) | S6_D01_ph_clean | 862 | 52 | 0.560001 | 0.723061 | 0.551081 | 0.070933 |
| OOD Within Range Land (n=862) | S6_D05_moddrop15_ph_clean | 862 | 52 | 0.565046 | 0.723248 | 0.550848 | -0.038613 |
| OOD Within Range Land (n=862) | S7_M03 | 862 | 52 | 0.618225 | 0.800091 | 0.450336 | -0.049798 |
| OOD Extreme |z|>5 Land (n=180) | S4_opt_xgboost_ph_clean | 180 | 25 | 0.634486 | 0.750849 | 0.416991 | 0.003934 |
| OOD Extreme |z|>5 Land (n=180) | S7_M05 | 180 | 25 | 0.455710 | 0.599595 | 0.628220 | -0.138314 |
| OOD Extreme |z|>5 Land (n=180) | S6_D01_ph_clean | 180 | 25 | 0.541426 | 0.675382 | 0.528296 | 0.128029 |
| OOD Extreme |z|>5 Land (n=180) | S6_D05_moddrop15_ph_clean | 180 | 25 | 0.526989 | 0.668055 | 0.538476 | 0.020477 |
| OOD Extreme |z|>5 Land (n=180) | S7_M03 | 180 | 25 | 0.606179 | 0.755805 | 0.409269 | 0.109707 |
| OOD |z|<=5 Land (n=766) | S4_opt_xgboost_ph_clean | 766 | 49 | 0.521152 | 0.660119 | 0.623699 | -0.041301 |
| OOD |z|<=5 Land (n=766) | S7_M05 | 766 | 49 | 0.572775 | 0.740971 | 0.525875 | -0.120260 |
| OOD |z|<=5 Land (n=766) | S6_D01_ph_clean | 766 | 49 | 0.565631 | 0.733538 | 0.535339 | 0.043553 |
| OOD |z|<=5 Land (n=766) | S6_D05_moddrop15_ph_clean | 766 | 49 | 0.575383 | 0.734922 | 0.533585 | -0.061241 |
| OOD |z|<=5 Land (n=766) | S7_M03 | 766 | 49 | 0.618609 | 0.800975 | 0.445976 | -0.085630 |
| Slope <2 deg [Exploratory] | S4_opt_xgboost_ph_clean | 335 | 32 | 0.494048 | 0.650932 | 0.435584 | 0.063279 |
| Slope <2 deg [Exploratory] | S7_M05 | 335 | 32 | 0.548891 | 0.727095 | 0.295776 | 0.105458 |
| Slope <2 deg [Exploratory] | S6_D01_ph_clean | 335 | 32 | 0.593429 | 0.791819 | 0.164819 | 0.083921 |
| Slope <2 deg [Exploratory] | S6_D05_moddrop15_ph_clean | 335 | 32 | 0.511807 | 0.674446 | 0.394070 | 0.095346 |
| Slope <2 deg [Exploratory] | S7_M03 | 335 | 32 | 0.586176 | 0.809648 | 0.126787 | 0.107919 |
| Slope 2-10 deg [Exploratory] | S4_opt_xgboost_ph_clean | 347 | 37 | 0.555827 | 0.702282 | 0.556644 | -0.166163 |
| Slope 2-10 deg [Exploratory] | S7_M05 | 347 | 37 | 0.562381 | 0.732521 | 0.517642 | -0.221951 |
| Slope 2-10 deg [Exploratory] | S6_D01_ph_clean | 347 | 37 | 0.581224 | 0.723152 | 0.529902 | -0.035940 |
| Slope 2-10 deg [Exploratory] | S6_D05_moddrop15_ph_clean | 347 | 37 | 0.592458 | 0.761854 | 0.478237 | -0.159435 |
| Slope 2-10 deg [Exploratory] | S7_M03 | 347 | 37 | 0.605140 | 0.758770 | 0.482453 | -0.139781 |
| Slope >10 deg [Exploratory] | S4_opt_xgboost_ph_clean | 264 | 21 | 0.587242 | 0.680312 | -0.070410 | 0.020951 |
| Slope >10 deg [Exploratory] | S7_M05 | 264 | 21 | 0.536929 | 0.679728 | -0.068573 | -0.285331 |
| Slope >10 deg [Exploratory] | S6_D01_ph_clean | 264 | 21 | 0.493356 | 0.623931 | 0.099659 | 0.154411 |
| Slope >10 deg [Exploratory] | S6_D05_moddrop15_ph_clean | 264 | 21 | 0.600619 | 0.728914 | -0.228817 | -0.075158 |
| Slope >10 deg [Exploratory] | S7_M03 | 264 | 21 | 0.668991 | 0.813889 | -0.532021 | -0.126871 |
| Elev <150 m [Exploratory] | S4_opt_xgboost_ph_clean | 403 | 32 | 0.553280 | 0.700000 | 0.628402 | -0.127779 |
| Elev <150 m [Exploratory] | S7_M05 | 403 | 32 | 0.584956 | 0.774954 | 0.544562 | -0.191718 |
| Elev <150 m [Exploratory] | S6_D01_ph_clean | 403 | 32 | 0.558838 | 0.735569 | 0.589679 | 0.074737 |
| Elev <150 m [Exploratory] | S6_D05_moddrop15_ph_clean | 403 | 32 | 0.572540 | 0.735042 | 0.590267 | -0.141063 |
| Elev <150 m [Exploratory] | S7_M03 | 403 | 32 | 0.645235 | 0.840567 | 0.464176 | -0.161184 |
| Elev 150-600 m [Exploratory] | S4_opt_xgboost_ph_clean | 363 | 16 | 0.445271 | 0.572554 | 0.621244 | -0.008359 |
| Elev 150-600 m [Exploratory] | S7_M05 | 363 | 16 | 0.549124 | 0.692987 | 0.445149 | -0.074572 |
| Elev 150-600 m [Exploratory] | S6_D01_ph_clean | 363 | 16 | 0.525390 | 0.688667 | 0.452046 | -0.021854 |
| Elev 150-600 m [Exploratory] | S6_D05_moddrop15_ph_clean | 363 | 16 | 0.511686 | 0.666712 | 0.486427 | -0.043728 |
| Elev 150-600 m [Exploratory] | S7_M03 | 363 | 16 | 0.539173 | 0.694383 | 0.442911 | -0.079468 |
| Elev >600 m [Exploratory] | S4_opt_xgboost_ph_clean | 180 | 16 | 0.715583 | 0.812408 | 0.078830 | 0.131116 |
| Elev >600 m [Exploratory] | S7_M05 | 180 | 16 | 0.476135 | 0.618816 | 0.465541 | -0.070467 |
| Elev >600 m [Exploratory] | S6_D01_ph_clean | 180 | 16 | 0.637788 | 0.760367 | 0.193066 | 0.190115 |
| Elev >600 m [Exploratory] | S6_D05_moddrop15_ph_clean | 180 | 16 | 0.661810 | 0.799191 | 0.108560 | 0.163870 |
| Elev >600 m [Exploratory] | S7_M03 | 180 | 16 | 0.706761 | 0.864391 | -0.042826 | 0.266437 |
| 90d Temp <18C [Exploratory] | S4_opt_xgboost_ph_clean | 154 | 17 | 0.796518 | 0.917416 | 0.295327 | 0.001558 |
| 90d Temp <18C [Exploratory] | S7_M05 | 154 | 17 | 0.699335 | 0.845190 | 0.401913 | 0.054977 |
| 90d Temp <18C [Exploratory] | S6_D01_ph_clean | 154 | 17 | 0.735579 | 0.863887 | 0.375160 | 0.119439 |
| 90d Temp <18C [Exploratory] | S6_D05_moddrop15_ph_clean | 154 | 17 | 0.750183 | 0.902491 | 0.318068 | 0.164834 |
| 90d Temp <18C [Exploratory] | S7_M03 | 154 | 17 | 0.679991 | 0.820503 | 0.436343 | 0.108388 |
| 90d Temp 18-26C [Exploratory] | S4_opt_xgboost_ph_clean | 449 | 25 | 0.434128 | 0.521257 | 0.751844 | -0.016704 |
| 90d Temp 18-26C [Exploratory] | S7_M05 | 449 | 25 | 0.461288 | 0.587154 | 0.685133 | -0.216491 |
| 90d Temp 18-26C [Exploratory] | S6_D01_ph_clean | 449 | 25 | 0.457804 | 0.587093 | 0.685199 | 0.030737 |
| 90d Temp 18-26C [Exploratory] | S6_D05_moddrop15_ph_clean | 449 | 25 | 0.492697 | 0.615824 | 0.653634 | -0.099688 |
| 90d Temp 18-26C [Exploratory] | S7_M03 | 449 | 25 | 0.593312 | 0.756482 | 0.477339 | -0.151421 |
| 90d Temp >26C [Exploratory] | S4_opt_xgboost_ph_clean | 343 | 27 | 0.570911 | 0.731742 | 0.436256 | -0.069004 |
| 90d Temp >26C [Exploratory] | S7_M05 | 343 | 27 | 0.600460 | 0.801734 | 0.323251 | -0.082444 |
| 90d Temp >26C [Exploratory] | S6_D01_ph_clean | 343 | 27 | 0.617774 | 0.809172 | 0.310637 | 0.070590 |
| 90d Temp >26C [Exploratory] | S6_D05_moddrop15_ph_clean | 343 | 27 | 0.579744 | 0.760443 | 0.391165 | -0.069531 |
| 90d Temp >26C [Exploratory] | S7_M03 | 343 | 27 | 0.617640 | 0.825319 | 0.282850 | 0.015893 |
| 90d Precip <50mm [Exploratory] | S4_opt_xgboost_ph_clean | 355 | 21 | 0.380098 | 0.449996 | 0.812736 | -0.147761 |
| 90d Precip <50mm [Exploratory] | S7_M05 | 355 | 21 | 0.438993 | 0.548681 | 0.721594 | -0.186265 |
| 90d Precip <50mm [Exploratory] | S6_D01_ph_clean | 355 | 21 | 0.382587 | 0.491679 | 0.776437 | -0.084722 |
| 90d Precip <50mm [Exploratory] | S6_D05_moddrop15_ph_clean | 355 | 21 | 0.414455 | 0.515410 | 0.754335 | -0.191322 |
| 90d Precip <50mm [Exploratory] | S7_M03 | 355 | 21 | 0.508862 | 0.649272 | 0.610157 | -0.300032 |
| 90d Precip 50-200mm [Exploratory] | S4_opt_xgboost_ph_clean | 289 | 16 | 0.589129 | 0.711578 | 0.598407 | 0.125744 |
| 90d Precip 50-200mm [Exploratory] | S7_M05 | 289 | 16 | 0.549625 | 0.680023 | 0.633234 | -0.055457 |
| 90d Precip 50-200mm [Exploratory] | S6_D01_ph_clean | 289 | 16 | 0.628601 | 0.756822 | 0.545715 | 0.155697 |
| 90d Precip 50-200mm [Exploratory] | S6_D05_moddrop15_ph_clean | 289 | 16 | 0.647397 | 0.796414 | 0.496940 | 0.081947 |
| 90d Precip 50-200mm [Exploratory] | S7_M03 | 289 | 16 | 0.668664 | 0.806528 | 0.484083 | 0.140023 |
| 90d Precip >200mm [Exploratory] | S4_opt_xgboost_ph_clean | 302 | 36 | 0.689460 | 0.847767 | 0.130793 | -0.049051 |
| 90d Precip >200mm [Exploratory] | S7_M05 | 302 | 36 | 0.682415 | 0.900256 | 0.019828 | -0.115447 |
| 90d Precip >200mm [Exploratory] | S6_D01_ph_clean | 302 | 36 | 0.706112 | 0.896866 | 0.027196 | 0.137372 |
| 90d Precip >200mm [Exploratory] | S6_D05_moddrop15_ph_clean | 302 | 36 | 0.666795 | 0.846589 | 0.133208 | 0.003349 |
| 90d Precip >200mm [Exploratory] | S7_M03 | 302 | 36 | 0.692306 | 0.921805 | -0.027656 | 0.066885 |

## 2. Organic Carbon Across Cohorts, OOD Flags, Modality & Terrain/Weather Strata
| stratum | model_id | n_samples | n_blocks | mae | rmse | r2 | mean_bias_pred_minus_true |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All Eligible (Cohort A, 948) | S7_M05 | 948 | 59 | 0.294027 | 0.542173 | 0.164203 | -0.058823 |
| All Eligible (Cohort A, 948) | S6_D01_oc_pct_clean | 948 | 59 | 0.298750 | 0.530255 | 0.200545 | -0.042663 |
| All Eligible (Cohort A, 948) | S7_M03 | 948 | 59 | 0.302750 | 0.524030 | 0.219204 | -0.077828 |
| All Eligible (Cohort A, 948) | S1_ridge_oc_pct_clean | 948 | 59 | 0.324984 | 0.564542 | 0.093814 | 0.000108 |
| All Eligible (Cohort A, 948) | S5_A10_random_forest_oc_pct_clean | 948 | 59 | 0.330880 | 0.562619 | 0.099977 | 0.013666 |
| Valid Land (Cohort C, 946) | S7_M05 | 946 | 57 | 0.293963 | 0.542520 | 0.163801 | -0.059633 |
| Valid Land (Cohort C, 946) | S6_D01_oc_pct_clean | 946 | 57 | 0.298519 | 0.530469 | 0.200535 | -0.043617 |
| Valid Land (Cohort C, 946) | S7_M03 | 946 | 57 | 0.302655 | 0.524326 | 0.218946 | -0.078726 |
| Valid Land (Cohort C, 946) | S1_ridge_oc_pct_clean | 946 | 57 | 0.323947 | 0.563549 | 0.097719 | 0.001014 |
| Valid Land (Cohort C, 946) | S5_A10_random_forest_oc_pct_clean | 946 | 57 | 0.330901 | 0.563007 | 0.099452 | 0.013017 |
| Complete 5-Mod (Cohort B, 919) | S7_M05 | 919 | 56 | 0.296525 | 0.548851 | 0.159986 | -0.066235 |
| Complete 5-Mod (Cohort B, 919) | S6_D01_oc_pct_clean | 919 | 56 | 0.302576 | 0.537014 | 0.195830 | -0.047693 |
| Complete 5-Mod (Cohort B, 919) | S7_M03 | 919 | 56 | 0.305894 | 0.530188 | 0.216143 | -0.084665 |
| Complete 5-Mod (Cohort B, 919) | S1_ridge_oc_pct_clean | 919 | 56 | 0.325195 | 0.568717 | 0.098077 | -0.007222 |
| Complete 5-Mod (Cohort B, 919) | S5_A10_random_forest_oc_pct_clean | 919 | 56 | 0.332474 | 0.568197 | 0.099725 | 0.007455 |
| Complete Raw 126 Land (Cohort E, 873) | S7_M05 | 873 | 55 | 0.269292 | 0.465523 | 0.223534 | -0.049312 |
| Complete Raw 126 Land (Cohort E, 873) | S6_D01_oc_pct_clean | 873 | 55 | 0.279989 | 0.460492 | 0.240225 | -0.027906 |
| Complete Raw 126 Land (Cohort E, 873) | S7_M03 | 873 | 55 | 0.282016 | 0.442517 | 0.298381 | -0.064342 |
| Complete Raw 126 Land (Cohort E, 873) | S1_ridge_oc_pct_clean | 873 | 55 | 0.301003 | 0.493921 | 0.125912 | 0.015532 |
| Complete Raw 126 Land (Cohort E, 873) | S5_A10_random_forest_oc_pct_clean | 873 | 55 | 0.308459 | 0.499823 | 0.104897 | 0.025399 |
| Incomplete Sat Land (n=27) | S7_M05 | 27 | 5 | 0.206755 | 0.243144 | -0.461908 | 0.165086 |
| Incomplete Sat Land (n=27) | S6_D01_oc_pct_clean | 27 | 5 | 0.160428 | 0.208831 | -0.078398 | 0.095130 |
| Incomplete Sat Land (n=27) | S7_M03 | 27 | 5 | 0.192425 | 0.253977 | -0.595070 | 0.123410 |
| Incomplete Sat Land (n=27) | S1_ridge_oc_pct_clean | 27 | 5 | 0.281442 | 0.344091 | -1.927772 | 0.281334 |
| Incomplete Sat Land (n=27) | S5_A10_random_forest_oc_pct_clean | 27 | 5 | 0.277345 | 0.342267 | -1.896812 | 0.202316 |
| OOD Any Range Exceedance Land (n=84) | S7_M05 | 84 | 11 | 0.338412 | 0.561501 | 0.224441 | -0.168012 |
| OOD Any Range Exceedance Land (n=84) | S6_D01_oc_pct_clean | 84 | 11 | 0.314315 | 0.521843 | 0.330124 | -0.098625 |
| OOD Any Range Exceedance Land (n=84) | S7_M03 | 84 | 11 | 0.349376 | 0.515852 | 0.345418 | -0.188500 |
| OOD Any Range Exceedance Land (n=84) | S1_ridge_oc_pct_clean | 84 | 11 | 0.442872 | 0.680663 | -0.139668 | -0.116665 |
| OOD Any Range Exceedance Land (n=84) | S5_A10_random_forest_oc_pct_clean | 84 | 11 | 0.372256 | 0.571088 | 0.197732 | -0.038902 |
| OOD Within Range Land (n=862) | S7_M05 | 862 | 52 | 0.289631 | 0.540634 | 0.148414 | -0.049072 |
| OOD Within Range Land (n=862) | S6_D01_oc_pct_clean | 862 | 52 | 0.296979 | 0.531302 | 0.177558 | -0.038256 |
| OOD Within Range Land (n=862) | S7_M03 | 862 | 52 | 0.298102 | 0.525144 | 0.196514 | -0.068029 |
| OOD Within Range Land (n=862) | S1_ridge_oc_pct_clean | 862 | 52 | 0.312358 | 0.550806 | 0.116067 | 0.012482 |
| OOD Within Range Land (n=862) | S5_A10_random_forest_oc_pct_clean | 862 | 52 | 0.326871 | 0.562214 | 0.079075 | 0.018076 |
| OOD Extreme |z|>5 Land (n=180) | S7_M05 | 180 | 25 | 0.276370 | 0.500394 | 0.084278 | -0.069049 |
| OOD Extreme |z|>5 Land (n=180) | S6_D01_oc_pct_clean | 180 | 25 | 0.259606 | 0.479109 | 0.160524 | -0.071927 |
| OOD Extreme |z|>5 Land (n=180) | S7_M03 | 180 | 25 | 0.314761 | 0.505110 | 0.066935 | -0.135954 |
| OOD Extreme |z|>5 Land (n=180) | S1_ridge_oc_pct_clean | 180 | 25 | 0.399374 | 0.602131 | -0.325937 | 0.047446 |
| OOD Extreme |z|>5 Land (n=180) | S5_A10_random_forest_oc_pct_clean | 180 | 25 | 0.293483 | 0.502367 | 0.077040 | -0.010768 |
| OOD |z|<=5 Land (n=766) | S7_M05 | 766 | 49 | 0.298097 | 0.551952 | 0.161382 | -0.057420 |
| OOD |z|<=5 Land (n=766) | S6_D01_oc_pct_clean | 766 | 49 | 0.307662 | 0.541832 | 0.191852 | -0.036964 |
| OOD |z|<=5 Land (n=766) | S7_M03 | 766 | 49 | 0.299811 | 0.528740 | 0.230435 | -0.065279 |
| OOD |z|<=5 Land (n=766) | S1_ridge_oc_pct_clean | 766 | 49 | 0.306222 | 0.554093 | 0.154866 | -0.009897 |
| OOD |z|<=5 Land (n=766) | S5_A10_random_forest_oc_pct_clean | 766 | 49 | 0.339694 | 0.576332 | 0.085663 | 0.018606 |
| Slope <2 deg [Exploratory] | S7_M05 | 335 | 32 | 0.209074 | 0.378559 | 0.154465 | -0.123584 |
| Slope <2 deg [Exploratory] | S6_D01_oc_pct_clean | 335 | 32 | 0.220019 | 0.374627 | 0.171938 | -0.108222 |
| Slope <2 deg [Exploratory] | S7_M03 | 335 | 32 | 0.220588 | 0.381524 | 0.141167 | -0.138226 |
| Slope <2 deg [Exploratory] | S1_ridge_oc_pct_clean | 335 | 32 | 0.225294 | 0.410812 | 0.004247 | -0.109358 |
| Slope <2 deg [Exploratory] | S5_A10_random_forest_oc_pct_clean | 335 | 32 | 0.220574 | 0.383214 | 0.133541 | -0.061459 |
| Slope 2-10 deg [Exploratory] | S7_M05 | 347 | 37 | 0.430570 | 0.759156 | 0.160556 | -0.088666 |
| Slope 2-10 deg [Exploratory] | S6_D01_oc_pct_clean | 347 | 37 | 0.430974 | 0.735350 | 0.212378 | -0.068381 |
| Slope 2-10 deg [Exploratory] | S7_M03 | 347 | 37 | 0.420719 | 0.714360 | 0.256699 | -0.080549 |
| Slope 2-10 deg [Exploratory] | S1_ridge_oc_pct_clean | 347 | 37 | 0.450911 | 0.770860 | 0.134473 | -0.030563 |
| Slope 2-10 deg [Exploratory] | S5_A10_random_forest_oc_pct_clean | 347 | 37 | 0.500128 | 0.793027 | 0.083978 | -0.004586 |
| Slope >10 deg [Exploratory] | S7_M05 | 264 | 21 | 0.222125 | 0.339585 | 0.025513 | 0.059678 |
| Slope >10 deg [Exploratory] | S6_D01_oc_pct_clean | 264 | 21 | 0.224031 | 0.345699 | -0.009894 | 0.070912 |
| Slope >10 deg [Exploratory] | S7_M03 | 264 | 21 | 0.251611 | 0.360089 | -0.095721 | -0.000830 |
| Slope >10 deg [Exploratory] | S1_ridge_oc_pct_clean | 264 | 21 | 0.282249 | 0.377916 | -0.206896 | 0.182576 |
| Slope >10 deg [Exploratory] | S5_A10_random_forest_oc_pct_clean | 264 | 21 | 0.248468 | 0.350535 | -0.038350 | 0.130659 |
| Elev <150 m [Exploratory] | S7_M05 | 403 | 32 | 0.410006 | 0.754322 | 0.183504 | -0.083825 |
| Elev <150 m [Exploratory] | S6_D01_oc_pct_clean | 403 | 32 | 0.423903 | 0.739478 | 0.215323 | -0.039126 |
| Elev <150 m [Exploratory] | S7_M03 | 403 | 32 | 0.396608 | 0.707445 | 0.281833 | -0.068312 |
| Elev <150 m [Exploratory] | S1_ridge_oc_pct_clean | 403 | 32 | 0.444830 | 0.777608 | 0.132316 | -0.061399 |
| Elev <150 m [Exploratory] | S5_A10_random_forest_oc_pct_clean | 403 | 32 | 0.490137 | 0.790061 | 0.104301 | 0.032867 |
| Elev 150-600 m [Exploratory] | S7_M05 | 363 | 16 | 0.179492 | 0.249759 | -0.162927 | -0.080452 |
| Elev 150-600 m [Exploratory] | S6_D01_oc_pct_clean | 363 | 16 | 0.184486 | 0.241712 | -0.089198 | -0.079165 |
| Elev 150-600 m [Exploratory] | S7_M03 | 363 | 16 | 0.192106 | 0.264505 | -0.304301 | -0.102086 |
| Elev 150-600 m [Exploratory] | S1_ridge_oc_pct_clean | 363 | 16 | 0.175070 | 0.239744 | -0.071536 | -0.006080 |
| Elev 150-600 m [Exploratory] | S5_A10_random_forest_oc_pct_clean | 363 | 16 | 0.176157 | 0.237406 | -0.050738 | -0.050130 |
| Elev >600 m [Exploratory] | S7_M05 | 180 | 16 | 0.265004 | 0.383567 | 0.043422 | 0.036515 |
| Elev >600 m [Exploratory] | S6_D01_oc_pct_clean | 180 | 16 | 0.247762 | 0.369853 | 0.110604 | 0.018018 |
| Elev >600 m [Exploratory] | S7_M03 | 180 | 16 | 0.315248 | 0.428062 | -0.191383 | -0.054935 |
| Elev >600 m [Exploratory] | S1_ridge_oc_pct_clean | 180 | 16 | 0.353537 | 0.446527 | -0.296383 | 0.155056 |
| Elev >600 m [Exploratory] | S5_A10_random_forest_oc_pct_clean | 180 | 16 | 0.286457 | 0.393345 | -0.005972 | 0.095919 |
| 90d Temp <18C [Exploratory] | S7_M05 | 154 | 17 | 0.334466 | 0.461813 | -0.013577 | -0.107164 |
| 90d Temp <18C [Exploratory] | S6_D01_oc_pct_clean | 154 | 17 | 0.320765 | 0.438807 | 0.084892 | -0.077082 |
| 90d Temp <18C [Exploratory] | S7_M03 | 154 | 17 | 0.352102 | 0.489845 | -0.140359 | -0.147492 |
| 90d Temp <18C [Exploratory] | S1_ridge_oc_pct_clean | 154 | 17 | 0.340023 | 0.468345 | -0.042455 | -0.035126 |
| 90d Temp <18C [Exploratory] | S5_A10_random_forest_oc_pct_clean | 154 | 17 | 0.344830 | 0.448998 | 0.041896 | -0.032187 |
| 90d Temp 18-26C [Exploratory] | S7_M05 | 449 | 25 | 0.156477 | 0.207856 | 0.208112 | -0.002759 |
| 90d Temp 18-26C [Exploratory] | S6_D01_oc_pct_clean | 449 | 25 | 0.174813 | 0.221682 | 0.099261 | 0.001352 |
| 90d Temp 18-26C [Exploratory] | S7_M03 | 449 | 25 | 0.186994 | 0.236940 | -0.029000 | -0.048350 |
| 90d Temp 18-26C [Exploratory] | S1_ridge_oc_pct_clean | 449 | 25 | 0.196070 | 0.268833 | -0.324656 | 0.093515 |
| 90d Temp 18-26C [Exploratory] | S5_A10_random_forest_oc_pct_clean | 449 | 25 | 0.163984 | 0.214843 | 0.153980 | 0.039554 |
| 90d Temp >26C [Exploratory] | S7_M05 | 343 | 27 | 0.455751 | 0.812065 | 0.164939 | -0.112743 |
| 90d Temp >26C [Exploratory] | S6_D01_oc_pct_clean | 343 | 27 | 0.450466 | 0.790771 | 0.208160 | -0.087458 |
| 90d Temp >26C [Exploratory] | S7_M03 | 343 | 27 | 0.431860 | 0.759609 | 0.269338 | -0.087616 |
| 90d Temp >26C [Exploratory] | S1_ridge_oc_pct_clean | 343 | 27 | 0.484124 | 0.826331 | 0.135342 | -0.103846 |
| 90d Temp >26C [Exploratory] | S5_A10_random_forest_oc_pct_clean | 343 | 27 | 0.543148 | 0.850466 | 0.084095 | -0.001426 |
| 90d Precip <50mm [Exploratory] | S7_M05 | 355 | 21 | 0.274225 | 0.584879 | 0.278172 | -0.152280 |
| 90d Precip <50mm [Exploratory] | S6_D01_oc_pct_clean | 355 | 21 | 0.280665 | 0.547686 | 0.367056 | -0.135206 |
| 90d Precip <50mm [Exploratory] | S7_M03 | 355 | 21 | 0.249500 | 0.481109 | 0.511585 | -0.132122 |
| 90d Precip <50mm [Exploratory] | S1_ridge_oc_pct_clean | 355 | 21 | 0.285970 | 0.614467 | 0.203294 | -0.093958 |
| 90d Precip <50mm [Exploratory] | S5_A10_random_forest_oc_pct_clean | 355 | 21 | 0.311023 | 0.626484 | 0.171827 | -0.100961 |
| 90d Precip 50-200mm [Exploratory] | S7_M05 | 289 | 16 | 0.203216 | 0.292811 | -0.001979 | -0.044853 |
| 90d Precip 50-200mm [Exploratory] | S6_D01_oc_pct_clean | 289 | 16 | 0.209617 | 0.286634 | 0.039846 | -0.039421 |
| 90d Precip 50-200mm [Exploratory] | S7_M03 | 289 | 16 | 0.246654 | 0.339265 | -0.345126 | -0.102298 |
| 90d Precip 50-200mm [Exploratory] | S1_ridge_oc_pct_clean | 289 | 16 | 0.245339 | 0.319244 | -0.191053 | 0.016124 |
| 90d Precip 50-200mm [Exploratory] | S5_A10_random_forest_oc_pct_clean | 289 | 16 | 0.263166 | 0.338631 | -0.340101 | 0.055835 |
| 90d Precip >200mm [Exploratory] | S7_M05 | 302 | 36 | 0.404004 | 0.661665 | 0.041974 | 0.035130 |
| 90d Precip >200mm [Exploratory] | S6_D01_oc_pct_clean | 302 | 36 | 0.404580 | 0.670999 | 0.014754 | 0.060031 |
| 90d Precip >200mm [Exploratory] | S7_M03 | 302 | 36 | 0.418729 | 0.692049 | -0.048033 | 0.006597 |
| 90d Precip >200mm [Exploratory] | S1_ridge_oc_pct_clean | 302 | 36 | 0.443812 | 0.673398 | 0.007696 | 0.098194 |
| 90d Precip >200mm [Exploratory] | S5_A10_random_forest_oc_pct_clean | 302 | 36 | 0.419087 | 0.649476 | 0.076945 | 0.106023 |