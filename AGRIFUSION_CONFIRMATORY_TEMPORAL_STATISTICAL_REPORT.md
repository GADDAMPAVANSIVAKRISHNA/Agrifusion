# AgriFusion Phase 7 Step 5 — Matched-Denominator Temporal Sensitivity Statistics

> **Strict Matched-Denominator Policy:** Every comparison below pairs predictions on the **exact identical `sample_uid` list** across scenarios (`5,000` paired block sign-flip permutations + `1,000` paired block-bootstrap replicates, `seed=42`). Never compare the `634`-site strict all-predictor tabular subset against an unmatched `946`-site cohort.

- **126-Predictor Spectral Summary Limitation:** For `S4_opt_xgboost_ph_clean` and `S1_ridge_oc_pct_clean`, shifting weather to `[d-90, d-1]` renders **`634` terrestrial sites (`NoDay0Sat_Land_634`) strictly pre-Day-0 across ALL `126` predictors**, whereas **`312` terrestrial sites (`HasDay0Sat_Land_312`)** retain Day-0 single-scene spectral bands (no additional satellite extraction performed).

## Full Matched Paired Temporal Sensitivity Table
| subset_id | target_name | model_id | scenario_ref | scenario_alt | all_predictors_strictly_pre_day0 | n_samples | n_blocks | mae_ref | mae_alt | delta_mae_alt_minus_ref | ci95_lo | ci95_hi | signflip_p_5000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cohort_C_946 | ph_clean | S4_opt_xgboost_ph_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | False | 946 | 57 | 0.542717 | 0.544575 | 0.001858 | -0.007447 | 0.012062 | 0.798640 |
| Cohort_C_946 | ph_clean | S7_M05 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.550501 | 0.560481 | 0.009980 | 0.003679 | 0.020213 | 0.007199 |
| Cohort_C_946 | ph_clean | S6_D01_ph_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.561025 | 0.569575 | 0.008550 | -0.001092 | 0.017034 | 0.132773 |
| Cohort_C_946 | ph_clean | S6_D05_moddrop15_ph_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.566175 | 0.578229 | 0.012054 | 0.002372 | 0.024329 | 0.054589 |
| Cohort_C_946 | ph_clean | S7_M03 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.616243 | 0.620174 | 0.003930 | -0.000257 | 0.009607 | 0.122176 |
| Cohort_C_946 | oc_pct_clean | S7_M05 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.293963 | 0.296838 | 0.002876 | -0.000052 | 0.008083 | 0.147171 |
| Cohort_C_946 | oc_pct_clean | S6_D01_oc_pct_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.298519 | 0.300894 | 0.002375 | -0.001435 | 0.008467 | 0.364927 |
| Cohort_C_946 | oc_pct_clean | S7_M03 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.302655 | 0.307956 | 0.005301 | -0.000915 | 0.015061 | 0.256749 |
| Cohort_C_946 | oc_pct_clean | S1_ridge_oc_pct_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | False | 946 | 57 | 0.323947 | 0.323148 | -0.000799 | -0.002103 | 0.000506 | 0.197361 |
| Cohort_C_946 | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.330901 | 0.331012 | 0.000111 | -0.002259 | 0.002387 | 0.920616 |
| Cohort_C_946 | ph_clean | S4_opt_xgboost_ph_clean | primary_inclusive | strict_truncated89_wx_pre_day0_sat | False | 946 | 57 | 0.542717 | 0.542340 | -0.000376 | -0.008460 | 0.008651 | 0.928614 |
| Cohort_C_946 | ph_clean | S7_M05 | primary_inclusive | strict_truncated89_wx_pre_day0_sat | True | 946 | 57 | 0.550501 | 0.558575 | 0.008074 | -0.002599 | 0.016807 | 0.139772 |
| Cohort_C_946 | ph_clean | S6_D01_ph_clean | primary_inclusive | strict_truncated89_wx_pre_day0_sat | True | 946 | 57 | 0.561025 | 0.572244 | 0.011219 | -0.001515 | 0.024292 | 0.157169 |
| Cohort_C_946 | ph_clean | S6_D05_moddrop15_ph_clean | primary_inclusive | strict_truncated89_wx_pre_day0_sat | True | 946 | 57 | 0.566175 | 0.569914 | 0.003739 | -0.002287 | 0.010168 | 0.237153 |
| Cohort_C_946 | ph_clean | S7_M03 | primary_inclusive | strict_truncated89_wx_pre_day0_sat | True | 946 | 57 | 0.616243 | 0.623973 | 0.007730 | 0.000478 | 0.015741 | 0.085383 |
| Cohort_C_946 | oc_pct_clean | S7_M05 | primary_inclusive | strict_truncated89_wx_pre_day0_sat | True | 946 | 57 | 0.293963 | 0.295077 | 0.001114 | -0.004900 | 0.007010 | 0.713657 |
| Cohort_C_946 | oc_pct_clean | S6_D01_oc_pct_clean | primary_inclusive | strict_truncated89_wx_pre_day0_sat | True | 946 | 57 | 0.298519 | 0.303800 | 0.005281 | -0.001287 | 0.013760 | 0.150570 |
| Cohort_C_946 | oc_pct_clean | S7_M03 | primary_inclusive | strict_truncated89_wx_pre_day0_sat | True | 946 | 57 | 0.302655 | 0.309558 | 0.006903 | 0.001149 | 0.015500 | 0.041592 |
| Cohort_C_946 | oc_pct_clean | S1_ridge_oc_pct_clean | primary_inclusive | strict_truncated89_wx_pre_day0_sat | False | 946 | 57 | 0.323947 | 0.321544 | -0.002403 | -0.005543 | 0.000530 | 0.131374 |
| Cohort_C_946 | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | primary_inclusive | strict_truncated89_wx_pre_day0_sat | True | 946 | 57 | 0.330901 | 0.331253 | 0.000353 | -0.001323 | 0.002309 | 0.728854 |
| Cohort_C_946 | ph_clean | S7_M05 | primary_inclusive | sat_only_day0_excluded_inclusive_wx | True | 946 | 57 | 0.550501 | 0.550727 | 0.000227 | -0.002692 | 0.003529 | 0.886023 |
| Cohort_C_946 | ph_clean | S6_D05_moddrop15_ph_clean | primary_inclusive | sat_only_day0_excluded_inclusive_wx | True | 946 | 57 | 0.566175 | 0.568968 | 0.002793 | -0.001698 | 0.010058 | 0.439912 |
| Cohort_C_946 | ph_clean | S7_M03 | primary_inclusive | sat_only_day0_excluded_inclusive_wx | True | 946 | 57 | 0.616243 | 0.617130 | 0.000887 | -0.001873 | 0.004501 | 0.565687 |
| Cohort_C_946 | oc_pct_clean | S7_M05 | primary_inclusive | sat_only_day0_excluded_inclusive_wx | True | 946 | 57 | 0.293963 | 0.294138 | 0.000176 | -0.000833 | 0.001958 | 0.742052 |
| Cohort_C_946 | oc_pct_clean | S7_M03 | primary_inclusive | sat_only_day0_excluded_inclusive_wx | True | 946 | 57 | 0.302655 | 0.303169 | 0.000514 | -0.000696 | 0.002465 | 0.539492 |
| Cohort_C_946 | ph_clean | S4_opt_xgboost_ph_clean | strict_truncated89_wx_pre_day0_sat | strict_shifted90_wx_pre_day0_sat | False | 946 | 57 | 0.542340 | 0.544575 | 0.002234 | -0.004098 | 0.007065 | 0.510098 |
| Cohort_C_946 | ph_clean | S7_M05 | strict_truncated89_wx_pre_day0_sat | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.558575 | 0.560481 | 0.001906 | -0.005505 | 0.012134 | 0.645071 |
| Cohort_C_946 | ph_clean | S6_D01_ph_clean | strict_truncated89_wx_pre_day0_sat | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.572244 | 0.569575 | -0.002669 | -0.011852 | 0.005570 | 0.684663 |
| Cohort_C_946 | ph_clean | S6_D05_moddrop15_ph_clean | strict_truncated89_wx_pre_day0_sat | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.569914 | 0.578229 | 0.008315 | -0.000396 | 0.018640 | 0.134973 |
| Cohort_C_946 | ph_clean | S7_M03 | strict_truncated89_wx_pre_day0_sat | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.623973 | 0.620174 | -0.003800 | -0.008793 | 0.002061 | 0.233353 |
| Cohort_C_946 | oc_pct_clean | S7_M05 | strict_truncated89_wx_pre_day0_sat | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.295077 | 0.296838 | 0.001762 | -0.001749 | 0.007904 | 0.509898 |
| Cohort_C_946 | oc_pct_clean | S6_D01_oc_pct_clean | strict_truncated89_wx_pre_day0_sat | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.303800 | 0.300894 | -0.002906 | -0.007388 | 0.002463 | 0.262547 |
| Cohort_C_946 | oc_pct_clean | S7_M03 | strict_truncated89_wx_pre_day0_sat | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.309558 | 0.307956 | -0.001602 | -0.004108 | 0.001314 | 0.298540 |
| Cohort_C_946 | oc_pct_clean | S1_ridge_oc_pct_clean | strict_truncated89_wx_pre_day0_sat | strict_shifted90_wx_pre_day0_sat | False | 946 | 57 | 0.321544 | 0.323148 | 0.001604 | -0.001081 | 0.004603 | 0.246751 |
| Cohort_C_946 | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | strict_truncated89_wx_pre_day0_sat | strict_shifted90_wx_pre_day0_sat | True | 946 | 57 | 0.331253 | 0.331012 | -0.000241 | -0.002152 | 0.001270 | 0.795441 |
| NoDay0Sat_Land_634 | ph_clean | S4_opt_xgboost_ph_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 634 | 40 | 0.573083 | 0.576375 | 0.003291 | -0.008129 | 0.016501 | 0.690862 |
| NoDay0Sat_Land_634 | ph_clean | S7_M05 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 634 | 40 | 0.553354 | 0.563400 | 0.010045 | 0.003430 | 0.017649 | 0.018596 |
| NoDay0Sat_Land_634 | ph_clean | S6_D01_ph_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 634 | 40 | 0.604580 | 0.612900 | 0.008320 | -0.002188 | 0.016785 | 0.204159 |
| NoDay0Sat_Land_634 | ph_clean | S6_D05_moddrop15_ph_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 634 | 40 | 0.584214 | 0.592998 | 0.008784 | 0.000075 | 0.018516 | 0.108178 |
| NoDay0Sat_Land_634 | ph_clean | S7_M03 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 634 | 40 | 0.648757 | 0.652481 | 0.003725 | -0.000049 | 0.009125 | 0.114177 |
| NoDay0Sat_Land_634 | oc_pct_clean | S7_M05 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 634 | 40 | 0.327753 | 0.330741 | 0.002989 | -0.000231 | 0.008912 | 0.138372 |
| NoDay0Sat_Land_634 | oc_pct_clean | S6_D01_oc_pct_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 634 | 40 | 0.314084 | 0.317688 | 0.003604 | -0.000345 | 0.011908 | 0.186963 |
| NoDay0Sat_Land_634 | oc_pct_clean | S7_M03 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 634 | 40 | 0.327421 | 0.333196 | 0.005776 | -0.000296 | 0.018350 | 0.177365 |
| NoDay0Sat_Land_634 | oc_pct_clean | S1_ridge_oc_pct_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 634 | 40 | 0.350507 | 0.349712 | -0.000794 | -0.002508 | 0.000706 | 0.341732 |
| NoDay0Sat_Land_634 | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 634 | 40 | 0.364952 | 0.365857 | 0.000905 | -0.001925 | 0.004028 | 0.584083 |
| HasDay0Sat_Land_312 | ph_clean | S4_opt_xgboost_ph_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | False | 312 | 33 | 0.481010 | 0.479956 | -0.001055 | -0.008962 | 0.007932 | 0.772446 |
| HasDay0Sat_Land_312 | ph_clean | S7_M05 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 312 | 33 | 0.544702 | 0.554550 | 0.009848 | -0.004539 | 0.029699 | 0.232354 |
| HasDay0Sat_Land_312 | ph_clean | S6_D01_ph_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 312 | 33 | 0.472518 | 0.481536 | 0.009018 | -0.000806 | 0.025882 | 0.132174 |
| HasDay0Sat_Land_312 | ph_clean | S6_D05_moddrop15_ph_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 312 | 33 | 0.529517 | 0.548218 | 0.018700 | -0.001473 | 0.051913 | 0.151570 |
| HasDay0Sat_Land_312 | ph_clean | S7_M03 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 312 | 33 | 0.550175 | 0.554523 | 0.004348 | -0.004351 | 0.016995 | 0.381924 |
| HasDay0Sat_Land_312 | oc_pct_clean | S7_M05 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 312 | 33 | 0.225299 | 0.227946 | 0.002647 | -0.002038 | 0.011295 | 0.383923 |
| HasDay0Sat_Land_312 | oc_pct_clean | S6_D01_oc_pct_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 312 | 33 | 0.266888 | 0.266768 | -0.000120 | -0.006808 | 0.003552 | 0.983403 |
| HasDay0Sat_Land_312 | oc_pct_clean | S7_M03 | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 312 | 33 | 0.252331 | 0.256667 | 0.004336 | -0.004500 | 0.018572 | 0.577884 |
| HasDay0Sat_Land_312 | oc_pct_clean | S1_ridge_oc_pct_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | False | 312 | 33 | 0.269975 | 0.269167 | -0.000808 | -0.001784 | 0.000552 | 0.254749 |
| HasDay0Sat_Land_312 | oc_pct_clean | S5_A10_random_forest_oc_pct_clean | primary_inclusive | strict_shifted90_wx_pre_day0_sat | True | 312 | 33 | 0.261707 | 0.260204 | -0.001503 | -0.006157 | 0.001296 | 0.390322 |