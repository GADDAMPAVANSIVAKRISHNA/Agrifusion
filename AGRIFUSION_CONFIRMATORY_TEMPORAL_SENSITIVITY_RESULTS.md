# AgriFusion Phase 7 Step 4 — Temporal & Same-Day Observation Sensitivity Results

## 1. Window Definitions & Reconstruction Transparency
- **Primary Inclusive (`Cohort_C`, `n=946` Land):** Original training-compatible `[d-89, d]` ERA5-Land weather + `[d-45, d]` S1/S2 + `[d-60, d]` Landsat.
- **Strict Full Shifted 90d (`Cohort_D_shifted90_CohortC_Land`, `n=946` Land):** Complete Step 4 `[d-90, d-1]` ERA5-Land (`90/90` daily obs across all 946 terrestrial sites via `122` newly extracted `d-90` grid-dates) + Day-0-excluded **fixed-window** satellite sequences (`44-day` S1/S2, `59-day` Landsat realized windows where Day 0 existed). *Note: sequence windows are Day-0-removed fixed windows, NOT 45/60-day shifted satellite archives.*
- **Fixed-Window Day-0 Removed (`Cohort_D_truncated89_CohortC_Land`, `n=946` Land):** Original fixed `[d-89, d-1]` shortened `89d`/`59d`/`29d`/`13d`/`6d` weather + Day-0-excluded satellite sequences.
- **Satellite-Only Day-0 Excluded (`Cohort_D_sat_only_day0_CohortC_Land`, `n=946` Land):** Sequence DL models (`S7_M03`, `S7_M05`, `S6_D05_moddrop15_ph_clean`) keeping inclusive `[d-89, d]` weather while removing Day-0 satellite frames.
- **Tabular 126 Spectral Limitation:** Step 2 caches retained single-scene multi-band reflectance (`B2–B12`, Landsat optical/thermal bands) ONLY for each site's latest scene. Thus for `S4_opt_xgboost_ph_clean` and `S1_ridge_oc_pct_clean`, shifting weather to `[d-90, d-1]` makes **ALL `126` predictors strictly pre-Day-0 on `634` terrestrial sites (`No_Day0_Sat_Land`)**, whereas `312` sites with a Day-0 latest satellite scene (`Has_Day0_Sat_Land`) retain Day-0 spectral summaries without fabricating missing prior scenes.

## 2. Full Temporal Sensitivity Comparison Table (`Cohort C` Terrestrial)
| cohort_id | target_name | model_id | n_samples | mae | rmse | r2 | mean_bias_pred_minus_true |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cohort_C | oc_pct_clean | S1_ridge_oc_pct_clean | 946 | 0.323947 | 0.563549 | 0.097719 | 0.001014 |
| Cohort_D_shifted90_CohortC_Land | oc_pct_clean | S1_ridge_oc_pct_clean | 946 | 0.323148 | 0.562005 | 0.102655 | 0.000483 |
| Cohort_D_shifted90_NoDay0Sat_Land | oc_pct_clean | S1_ridge_oc_pct_clean | 634 | 0.349712 | 0.626007 | 0.145942 | -0.061190 |
| Cohort_D_truncated89_CohortC_Land | oc_pct_clean | S1_ridge_oc_pct_clean | 946 | 0.321544 | 0.563413 | 0.098155 | -0.006665 |
| No_Day0_Sat_Land_Primary | oc_pct_clean | S1_ridge_oc_pct_clean | 634 | 0.350507 | 0.627960 | 0.140605 | -0.061433 |
| Cohort_C | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 946 | 0.330901 | 0.563007 | 0.099452 | 0.013017 |
| Cohort_D_shifted90_CohortC_Land | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 946 | 0.331012 | 0.563285 | 0.098564 | 0.013110 |
| Cohort_D_shifted90_NoDay0Sat_Land | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 634 | 0.365857 | 0.637167 | 0.115218 | -0.044367 |
| Cohort_D_truncated89_CohortC_Land | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 946 | 0.331253 | 0.563496 | 0.097887 | 0.013871 |
| No_Day0_Sat_Land_Primary | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 634 | 0.364952 | 0.636234 | 0.117809 | -0.043818 |
| Cohort_C | oc_pct_clean | S6_D01_oc_pct_clean | 946 | 0.298519 | 0.530469 | 0.200535 | -0.043617 |
| Cohort_D_shifted90_CohortC_Land | oc_pct_clean | S6_D01_oc_pct_clean | 946 | 0.300894 | 0.532455 | 0.194539 | -0.040852 |
| Cohort_D_shifted90_NoDay0Sat_Land | oc_pct_clean | S6_D01_oc_pct_clean | 634 | 0.317688 | 0.585647 | 0.252516 | -0.120354 |
| Cohort_D_truncated89_CohortC_Land | oc_pct_clean | S6_D01_oc_pct_clean | 946 | 0.303800 | 0.530459 | 0.200565 | -0.033270 |
| No_Day0_Sat_Land_Primary | oc_pct_clean | S6_D01_oc_pct_clean | 634 | 0.314084 | 0.581771 | 0.262379 | -0.123144 |
| Cohort_C | oc_pct_clean | S7_M03 | 946 | 0.302655 | 0.524326 | 0.218946 | -0.078726 |
| Cohort_D_sat_only_day0_CohortC_Land | oc_pct_clean | S7_M03 | 946 | 0.303169 | 0.525151 | 0.216484 | -0.074418 |
| Cohort_D_shifted90_CohortC_Land | oc_pct_clean | S7_M03 | 946 | 0.307956 | 0.528779 | 0.205623 | -0.070389 |
| Cohort_D_shifted90_NoDay0Sat_Land | oc_pct_clean | S7_M03 | 634 | 0.333196 | 0.585893 | 0.251889 | -0.140048 |
| Cohort_D_truncated89_CohortC_Land | oc_pct_clean | S7_M03 | 946 | 0.309558 | 0.531505 | 0.197411 | -0.071420 |
| No_Day0_Sat_Land_Primary | oc_pct_clean | S7_M03 | 634 | 0.327421 | 0.581414 | 0.263285 | -0.144619 |
| Cohort_C | oc_pct_clean | S7_M05 | 946 | 0.293963 | 0.542520 | 0.163801 | -0.059633 |
| Cohort_D_sat_only_day0_CohortC_Land | oc_pct_clean | S7_M05 | 946 | 0.294138 | 0.543007 | 0.162299 | -0.056352 |
| Cohort_D_shifted90_CohortC_Land | oc_pct_clean | S7_M05 | 946 | 0.296838 | 0.545552 | 0.154428 | -0.054968 |
| Cohort_D_shifted90_NoDay0Sat_Land | oc_pct_clean | S7_M05 | 634 | 0.330741 | 0.619645 | 0.163213 | -0.118923 |
| Cohort_D_truncated89_CohortC_Land | oc_pct_clean | S7_M05 | 946 | 0.295077 | 0.539204 | 0.173990 | -0.053526 |
| No_Day0_Sat_Land_Primary | oc_pct_clean | S7_M05 | 634 | 0.327753 | 0.616958 | 0.170454 | -0.119694 |
| Cohort_C | ph_clean | S4_opt_xgboost_ph_clean | 946 | 0.542717 | 0.678318 | 0.603048 | -0.032694 |
| Cohort_D_shifted90_CohortC_Land | ph_clean | S4_opt_xgboost_ph_clean | 946 | 0.544575 | 0.681094 | 0.599792 | -0.031152 |
| Cohort_D_shifted90_NoDay0Sat_Land | ph_clean | S4_opt_xgboost_ph_clean | 634 | 0.576375 | 0.720660 | 0.561757 | 0.007095 |
| Cohort_D_truncated89_CohortC_Land | ph_clean | S4_opt_xgboost_ph_clean | 946 | 0.542340 | 0.679532 | 0.601626 | -0.035258 |
| No_Day0_Sat_Land_Primary | ph_clean | S4_opt_xgboost_ph_clean | 634 | 0.573083 | 0.717491 | 0.565604 | 0.003591 |
| Cohort_C | ph_clean | S6_D01_ph_clean | 946 | 0.561025 | 0.722833 | 0.549238 | 0.059626 |
| Cohort_D_shifted90_CohortC_Land | ph_clean | S6_D01_ph_clean | 946 | 0.569575 | 0.733136 | 0.536297 | 0.059776 |
| Cohort_D_shifted90_NoDay0Sat_Land | ph_clean | S6_D01_ph_clean | 634 | 0.612900 | 0.784521 | 0.480647 | 0.052270 |
| Cohort_D_truncated89_CohortC_Land | ph_clean | S6_D01_ph_clean | 946 | 0.572244 | 0.733734 | 0.535539 | 0.069791 |
| No_Day0_Sat_Land_Primary | ph_clean | S6_D01_ph_clean | 634 | 0.604580 | 0.775084 | 0.493067 | 0.049800 |
| Cohort_C | ph_clean | S6_D05_moddrop15_ph_clean | 946 | 0.566175 | 0.722675 | 0.549435 | -0.045692 |
| Cohort_D_sat_only_day0_CohortC_Land | ph_clean | S6_D05_moddrop15_ph_clean | 946 | 0.568968 | 0.724937 | 0.546610 | -0.044717 |
| Cohort_D_shifted90_CohortC_Land | ph_clean | S6_D05_moddrop15_ph_clean | 946 | 0.578229 | 0.734373 | 0.534731 | -0.045882 |
| Cohort_D_shifted90_NoDay0Sat_Land | ph_clean | S6_D05_moddrop15_ph_clean | 634 | 0.592998 | 0.760135 | 0.512432 | -0.027243 |
| Cohort_D_truncated89_CohortC_Land | ph_clean | S6_D05_moddrop15_ph_clean | 946 | 0.569914 | 0.725877 | 0.545433 | -0.050537 |
| No_Day0_Sat_Land_Primary | ph_clean | S6_D05_moddrop15_ph_clean | 634 | 0.584214 | 0.751338 | 0.523653 | -0.028532 |
| Cohort_C | ph_clean | S7_M03 | 946 | 0.616243 | 0.792579 | 0.458054 | -0.048462 |
| Cohort_D_sat_only_day0_CohortC_Land | ph_clean | S7_M03 | 946 | 0.617130 | 0.793230 | 0.457163 | -0.044595 |
| Cohort_D_shifted90_CohortC_Land | ph_clean | S7_M03 | 946 | 0.620174 | 0.795941 | 0.453446 | -0.047494 |
| Cohort_D_shifted90_NoDay0Sat_Land | ph_clean | S7_M03 | 634 | 0.652481 | 0.839061 | 0.405926 | -0.004397 |
| Cohort_D_truncated89_CohortC_Land | ph_clean | S7_M03 | 946 | 0.623973 | 0.798981 | 0.449263 | -0.046453 |
| No_Day0_Sat_Land_Primary | ph_clean | S7_M03 | 634 | 0.648757 | 0.837235 | 0.408509 | -0.004983 |
| Cohort_C | ph_clean | S7_M05 | 946 | 0.550501 | 0.716223 | 0.557444 | -0.123696 |
| Cohort_D_sat_only_day0_CohortC_Land | ph_clean | S7_M05 | 946 | 0.550727 | 0.716197 | 0.557477 | -0.123375 |
| Cohort_D_shifted90_CohortC_Land | ph_clean | S7_M05 | 946 | 0.560481 | 0.724939 | 0.546607 | -0.126823 |
| Cohort_D_shifted90_NoDay0Sat_Land | ph_clean | S7_M05 | 634 | 0.563400 | 0.736171 | 0.542690 | -0.099896 |
| Cohort_D_truncated89_CohortC_Land | ph_clean | S7_M05 | 946 | 0.558575 | 0.724773 | 0.546816 | -0.135678 |
| No_Day0_Sat_Land_Primary | ph_clean | S7_M05 | 634 | 0.553354 | 0.727704 | 0.553149 | -0.098246 |

## 3. Observed Sensitivity Magnitudes
- **Satellite Sequence Day-0 Removal Only:** Removing Day-0 S1/S2/LS sequence frames altered `Cohort C` MAE by `<= 0.0028` pH units (`S6_D05` `+0.0028`, `S7_M03` `+0.0009`, `S7_M05` `+0.0002`) and `<= 0.0005` OC pp (`S7_M03` `+0.0005`, `S7_M05` `+0.0002`).
- **Full Strict Pre-Collection Shifted `90d` Weather + Pre-Day-0 Sat:** Across `6` fully strictly reconstructed static/sequence models (`44` static / `44+seq`), shifting weather to `[d-90, d-1]` increased MAE slightly by `+0.0039` to `+0.0121` pH units and `+0.0024` to `+0.0053` OC pp (`+0.0001` RF), while on `No_Day0_Sat_Land` (`n=634`, 100% strict across all 126 predictors) `S4` XGBoost pH shifted `+0.0033` (`0.573083 -> 0.576375`) and `S1` Ridge OC improved `-0.0008` (`0.350507 -> 0.349712`). Confirmatory skill does **not** collapse under strict pre-Day-0 temporal isolation.