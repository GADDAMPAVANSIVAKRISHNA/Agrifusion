# AgriFusion — Final Geographic Robustness Report

- **Generated (UTC):** `2026-12-19T07:37:05.596488+00:00`
- **Authorized Locations:** `948` (`59` blocks) | **Terrestrial Land (`Cohort C`):** `946` (`57` blocks) | **Complete 5-Modality (`Cohort B`):** `919` (`56` blocks) | **Zero-Imputation 126-Feature Land (`Cohort E`):** `873` (`55` blocks) | **Outside Top-3 Blocks:** `475` (`54` blocks) | **Incomplete-Modality Land:** `27` (`5` blocks) | **Represented States/UTs:** `20`.
- **Dominant-Block Concentration:** **`471 / 948` (`49.68%`)** reside in just 3 `50 km` blocks (`ind7755_50km_74_80`: `189`, `ind7755_50km_101_83`: `168`, `ind7755_50km_97_87`: `114`).
- **Privacy:** Zero raw GPS coordinates appear in this report or its visualizations.

## 1. Soil pH — Dominant-Block Exclusions & Equal-Block Weighting
| scenario_id | n_samples | n_blocks | model_id | mae | equal_block_weighted_mae | r2 | rank_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cohort_A_all | 948 | 59 | S4_opt_xgboost_ph_clean | 0.543347 | 0.729054 | 0.601907 | 1 |
| Cohort_A_all | 948 | 59 | S7_M05 | 0.552206 | 0.757910 | 0.553637 | 2 |
| Cohort_A_all | 948 | 59 | S6_D01_ph_clean | 0.561949 | 0.762473 | 0.547109 | 3 |
| Cohort_A_all | 948 | 59 | S6_D05_moddrop15_ph_clean | 0.567045 | 0.778523 | 0.547182 | 4 |
| Cohort_A_all | 948 | 59 | S7_M03 | 0.618444 | 0.770252 | 0.452730 | 5 |
| Cohort_C_land | 946 | 57 | S4_opt_xgboost_ph_clean | 0.542717 | 0.725101 | 0.603048 | 1 |
| Cohort_C_land | 946 | 57 | S7_M05 | 0.550501 | 0.736828 | 0.557444 | 2 |
| Cohort_C_land | 946 | 57 | S6_D01_ph_clean | 0.561025 | 0.754184 | 0.549238 | 3 |
| Cohort_C_land | 946 | 57 | S6_D05_moddrop15_ph_clean | 0.566175 | 0.771510 | 0.549435 | 4 |
| Cohort_C_land | 946 | 57 | S7_M03 | 0.616243 | 0.739063 | 0.458054 | 5 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S4_opt_xgboost_ph_clean | 0.586654 | 0.731501 | 0.554994 | 2 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S7_M05 | 0.581219 | 0.742353 | 0.520265 | 1 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S6_D01_ph_clean | 0.590891 | 0.759769 | 0.517842 | 3 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S6_D05_moddrop15_ph_clean | 0.617796 | 0.778869 | 0.494853 | 4 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S7_M03 | 0.670983 | 0.745172 | 0.395847 | 5 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S4_opt_xgboost_ph_clean | 0.570589 | 0.730663 | 0.528998 | 2 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S7_M05 | 0.548230 | 0.739968 | 0.506981 | 1 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S6_D01_ph_clean | 0.603002 | 0.761104 | 0.454295 | 4 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S6_D05_moddrop15_ph_clean | 0.579621 | 0.776289 | 0.478912 | 3 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S7_M03 | 0.615106 | 0.741163 | 0.396062 | 5 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S4_opt_xgboost_ph_clean | 0.527878 | 0.726424 | 0.576513 | 1 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S7_M05 | 0.576042 | 0.743484 | 0.482822 | 4 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S6_D01_ph_clean | 0.554673 | 0.756805 | 0.507026 | 2 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S6_D05_moddrop15_ph_clean | 0.555916 | 0.773840 | 0.521066 | 3 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S7_M03 | 0.599006 | 0.739010 | 0.438193 | 5 |
| Excl_All_Top3_Rem475 | 475 | 54 | S4_opt_xgboost_ph_clean | 0.632399 | 0.738878 | 0.378536 | 1 |
| Excl_All_Top3_Rem475 | 475 | 54 | S7_M05 | 0.640474 | 0.752715 | 0.310294 | 2 |
| Excl_All_Top3_Rem475 | 475 | 54 | S6_D01_ph_clean | 0.666250 | 0.769871 | 0.296028 | 4 |
| Excl_All_Top3_Rem475 | 475 | 54 | S6_D05_moddrop15_ph_clean | 0.652495 | 0.786513 | 0.321295 | 3 |
| Excl_All_Top3_Rem475 | 475 | 54 | S7_M03 | 0.671425 | 0.747520 | 0.256060 | 5 |

## 2. Organic Carbon — Dominant-Block Exclusions & Equal-Block Weighting
| scenario_id | n_samples | n_blocks | model_id | mae | equal_block_weighted_mae | r2 | rank_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cohort_A_all | 948 | 59 | S7_M05 | 0.294027 | 0.334727 | 0.164203 | 1 |
| Cohort_A_all | 948 | 59 | S6_D01_oc_pct_clean | 0.298750 | 0.337277 | 0.200545 | 2 |
| Cohort_A_all | 948 | 59 | S7_M03 | 0.302750 | 0.328902 | 0.219204 | 3 |
| Cohort_A_all | 948 | 59 | S1_ridge_oc_pct_clean | 0.324984 | 0.401415 | 0.093814 | 4 |
| Cohort_A_all | 948 | 59 | S5_A10_random_forest_oc_pct_clean | 0.330880 | 0.365506 | 0.099977 | 5 |
| Cohort_C_land | 946 | 57 | S7_M05 | 0.293963 | 0.335095 | 0.163801 | 1 |
| Cohort_C_land | 946 | 57 | S6_D01_oc_pct_clean | 0.298519 | 0.334784 | 0.200535 | 2 |
| Cohort_C_land | 946 | 57 | S7_M03 | 0.302655 | 0.328255 | 0.218946 | 3 |
| Cohort_C_land | 946 | 57 | S1_ridge_oc_pct_clean | 0.323947 | 0.386887 | 0.097719 | 4 |
| Cohort_C_land | 946 | 57 | S5_A10_random_forest_oc_pct_clean | 0.330901 | 0.367070 | 0.099452 | 5 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S7_M05 | 0.333087 | 0.338627 | 0.158759 | 1 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S6_D01_oc_pct_clean | 0.334683 | 0.338019 | 0.200048 | 2 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S7_M03 | 0.342291 | 0.331547 | 0.217163 | 3 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S1_ridge_oc_pct_clean | 0.372536 | 0.391486 | 0.091163 | 4 |
| Excl_Dom1_ind7755_50km_74_80_n189 | 757 | 56 | S5_A10_random_forest_oc_pct_clean | 0.380260 | 0.371246 | 0.091678 | 5 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S7_M05 | 0.328675 | 0.338700 | 0.157678 | 2 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S6_D01_oc_pct_clean | 0.325477 | 0.337661 | 0.204212 | 1 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S7_M03 | 0.334193 | 0.331321 | 0.219329 | 3 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S1_ridge_oc_pct_clean | 0.356696 | 0.390719 | 0.097272 | 4 |
| Excl_Dom2_ind7755_50km_101_83_n168 | 778 | 56 | S5_A10_random_forest_oc_pct_clean | 0.370168 | 0.370963 | 0.093673 | 5 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S7_M05 | 0.310132 | 0.337936 | 0.164980 | 2 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S6_D01_oc_pct_clean | 0.316655 | 0.337796 | 0.204612 | 3 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S7_M03 | 0.309721 | 0.329633 | 0.238765 | 1 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S1_ridge_oc_pct_clean | 0.329695 | 0.388760 | 0.113090 | 4 |
| Excl_Dom3_ind7755_50km_97_87_n114 | 832 | 56 | S5_A10_random_forest_oc_pct_clean | 0.348449 | 0.370002 | 0.103451 | 5 |
| Excl_All_Top3_Rem475 | 475 | 54 | S7_M05 | 0.441490 | 0.345444 | 0.157437 | 3 |
| Excl_All_Top3_Rem475 | 475 | 54 | S6_D01_oc_pct_clean | 0.432076 | 0.344245 | 0.212180 | 2 |
| Excl_All_Top3_Rem475 | 475 | 54 | S7_M03 | 0.429854 | 0.336277 | 0.242212 | 1 |
| Excl_All_Top3_Rem475 | 475 | 54 | S1_ridge_oc_pct_clean | 0.465092 | 0.397573 | 0.110997 | 4 |
| Excl_All_Top3_Rem475 | 475 | 54 | S5_A10_random_forest_oc_pct_clean | 0.504616 | 0.378479 | 0.093853 | 5 |

## 3. Ranking Changes & Nationwide Generalization Caution
- Excluding `Dom1` (`n=189`) or `Dom2` (`n=168`) flips `S7_M05` ahead of `S4_opt_xgboost` on Soil pH (`0.581219` vs `0.586654`; `0.548230` vs `0.570589`).
- Excluding all top 3 blocks leaves `475` sites (`54` blocks): pH MAE rises `+0.055` to `+0.105` units; OC MAE rises `+0.127` to `+0.174` pp and `S7_M03` becomes rank #1 (`0.429854`).
- Equal-block-weighted Cohort C MAE (`57` blocks) jumps substantially above sample-weighted MAE (e.g., `S4` pH `0.542717` → `0.725101`).
- **Do NOT claim nationwide uniform accuracy.**

## 4. State-Level Sample Counts (No GPS, `S4_opt_xgboost_ph_clean` Descriptive View)
| state_name | n_valid | n_blocks | mae | rmse | mean_bias_pred_minus_true | small_state_caution |
| --- | --- | --- | --- | --- | --- | --- |
| Madhya Pradesh | 189 | 1 | 0.366734 | 0.445111 | -0.123592 | True |
| Meghalaya | 168 | 1 | 0.413643 | 0.485111 | -0.165054 | True |
| West Bengal | 121 | 5 | 0.659927 | 0.732320 | 0.594587 | False |
| Andaman And Nicobar Islands | 77 | 5 | 0.576714 | 0.712258 | -0.337660 | False |
| Gujarat | 58 | 2 | 0.502215 | 0.608315 | 0.112488 | False |
| Himachal Pradesh | 53 | 4 | 1.029255 | 1.129691 | 0.059095 | False |
| Rajasthan | 44 | 5 | 0.313762 | 0.406936 | -0.290990 | False |
| Odisha | 43 | 10 | 1.089598 | 1.209215 | 0.855156 | False |
| Maharashtra | 42 | 3 | 0.416601 | 0.550229 | -0.317700 | False |
| Punjab | 41 | 3 | 0.444693 | 0.560375 | -0.236261 | False |
| Tamil Nadu | 28 | 4 | 0.953365 | 1.095825 | -0.916419 | False |
| Mizoram | 28 | 1 | 0.276277 | 0.317407 | 0.232238 | True |
| Andhra Pradesh | 16 | 5 | 0.565205 | 0.662817 | -0.305335 | True |
| Uttarakhand | 12 | 2 | 0.791976 | 0.806081 | -0.669045 | True |
| Karnataka | 9 | 2 | 0.510049 | 0.591610 | 0.510049 | True |
| Arunachal Pradesh | 5 | 3 | 0.770243 | 0.804060 | -0.770243 | True |
| Assam | 5 | 1 | 0.497615 | 0.552378 | 0.115296 | True |
| Jammu And Kashmir | 4 | 1 | 0.970988 | 1.091225 | -0.970988 | True |
| Bihar | 4 | 3 | 0.909063 | 1.311347 | -0.731716 | True |
| Sikkim | 1 | 1 | 0.536730 | 0.536730 | 0.536730 | True |
