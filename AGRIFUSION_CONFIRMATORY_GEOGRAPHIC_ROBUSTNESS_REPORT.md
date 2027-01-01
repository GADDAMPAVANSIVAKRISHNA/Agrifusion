# AgriFusion Phase 7 Step 5 — Dominant-Block Influence & Geographic Robustness Report

## 1. Sample-Weighted vs Equal-Block-Weighted Evaluation Questions
- **Sample-weighted metrics (`Cohort A n=948` / `Cohort C n=946`)** weight every soil sample equally — answering: *what is the expected error of a randomly drawn soil test from this SHC–SLUSI campaign?* Because the largest 3 blocks contain **`189 + 168 + 114 = 471 / 948` (`49.68%`)** observations (`49.79%` of Land), nearly half of sample-weighted metrics reflect just 3 local clusters.
- **Equal-block-weighted metrics (`59` Cohort A / `57` Land blocks)** weight every `50 km` spatial block equally — answering: *what is the expected error on a randomly chosen geographic region represented in this cohort?* Primary registered results remain Cohort A sample-weighted; equal-block-weighted estimates are reported side-by-side without silently redefining the primary endpoint.

### Cohort C (`n=946`, `57` Land Blocks) Sample-Weighted MAE with 95% Block-Bootstrap CI
| target_name | model_id | point_estimate | ci_95_lower | ci_95_upper | bootstrap_se |
| --- | --- | --- | --- | --- | --- |
| oc_pct_clean | S7_M05 | 0.293963 | 0.185456 | 0.569629 | 0.095946 |
| oc_pct_clean | S6_D01_oc_pct_clean | 0.298519 | 0.194321 | 0.545503 | 0.091333 |
| oc_pct_clean | S7_M03 | 0.302655 | 0.203425 | 0.534514 | 0.083803 |
| oc_pct_clean | S1_ridge_oc_pct_clean | 0.323947 | 0.210566 | 0.595472 | 0.096893 |
| oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 0.330901 | 0.212447 | 0.617225 | 0.102763 |
| ph_clean | S4_opt_xgboost_ph_clean | 0.542717 | 0.463996 | 0.674017 | 0.054486 |
| ph_clean | S7_M05 | 0.550501 | 0.466393 | 0.672700 | 0.051120 |
| ph_clean | S6_D01_ph_clean | 0.561025 | 0.482412 | 0.698986 | 0.056560 |
| ph_clean | S6_D05_moddrop15_ph_clean | 0.566175 | 0.483377 | 0.690184 | 0.054100 |
| ph_clean | S7_M03 | 0.616243 | 0.519494 | 0.743545 | 0.055840 |

### Cohort C (`57` Land Blocks) Equal-Block-Weighted Mean MAE with 95% Block-Bootstrap CI
| target_name | model_id | point_estimate | ci_95_lower | ci_95_upper | bootstrap_se |
| --- | --- | --- | --- | --- | --- |
| oc_pct_clean | S7_M03 | 0.328255 | 0.252857 | 0.414435 | 0.042973 |
| oc_pct_clean | S6_D01_oc_pct_clean | 0.334784 | 0.261712 | 0.424923 | 0.043708 |
| oc_pct_clean | S7_M05 | 0.335095 | 0.257115 | 0.433113 | 0.046286 |
| oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 0.367070 | 0.288739 | 0.465912 | 0.046373 |
| oc_pct_clean | S1_ridge_oc_pct_clean | 0.386887 | 0.285135 | 0.521554 | 0.060628 |
| ph_clean | S4_opt_xgboost_ph_clean | 0.725101 | 0.601963 | 0.871142 | 0.067135 |
| ph_clean | S7_M05 | 0.736828 | 0.593007 | 0.905053 | 0.079851 |
| ph_clean | S7_M03 | 0.739063 | 0.594312 | 0.904057 | 0.079555 |
| ph_clean | S6_D01_ph_clean | 0.754184 | 0.620630 | 0.903439 | 0.071805 |
| ph_clean | S6_D05_moddrop15_ph_clean | 0.771510 | 0.637574 | 0.923300 | 0.071817 |

## 2. Dominant-Block Exclusion Sensitivity (`189`, `168`, `114`, & All Top-3 Combined = `471`)
| target_name | scenario_id | omitted_n | n_samples | n_blocks | model_id | mae | rmse | r2 | mean_bias_pred_minus_true | equal_block_weighted_mae | delta_mae_vs_cohort_c | rank_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| oc_pct_clean | Cohort_A_all | 0 | 948 | 59 | S7_M05 | 0.294027 | 0.542173 | 0.164203 | -0.058823 | 0.334727 | 0.000064 | 1 |
| oc_pct_clean | Cohort_A_all | 0 | 948 | 59 | S6_D01_oc_pct_clean | 0.298750 | 0.530255 | 0.200545 | -0.042663 | 0.337277 | 0.000232 | 2 |
| oc_pct_clean | Cohort_A_all | 0 | 948 | 59 | S7_M03 | 0.302750 | 0.524030 | 0.219204 | -0.077828 | 0.328902 | 0.000094 | 3 |
| oc_pct_clean | Cohort_A_all | 0 | 948 | 59 | S1_ridge_oc_pct_clean | 0.324984 | 0.564542 | 0.093814 | 0.000108 | 0.401415 | 0.001037 | 4 |
| oc_pct_clean | Cohort_A_all | 0 | 948 | 59 | S5_A10_random_forest_oc_pct_clean | 0.330880 | 0.562619 | 0.099977 | 0.013666 | 0.365506 | -0.000021 | 5 |
| oc_pct_clean | Cohort_C_land | 0 | 946 | 57 | S7_M05 | 0.293963 | 0.542520 | 0.163801 | -0.059633 | 0.335095 | 0.000000 | 1 |
| oc_pct_clean | Cohort_C_land | 0 | 946 | 57 | S6_D01_oc_pct_clean | 0.298519 | 0.530469 | 0.200535 | -0.043617 | 0.334784 | 0.000000 | 2 |
| oc_pct_clean | Cohort_C_land | 0 | 946 | 57 | S7_M03 | 0.302655 | 0.524326 | 0.218946 | -0.078726 | 0.328255 | 0.000000 | 3 |
| oc_pct_clean | Cohort_C_land | 0 | 946 | 57 | S1_ridge_oc_pct_clean | 0.323947 | 0.563549 | 0.097719 | 0.001014 | 0.386887 | 0.000000 | 4 |
| oc_pct_clean | Cohort_C_land | 0 | 946 | 57 | S5_A10_random_forest_oc_pct_clean | 0.330901 | 0.563007 | 0.099452 | 0.013017 | 0.367070 | 0.000000 | 5 |
| oc_pct_clean | Excl_All_Top3_Rem475 | 471 | 475 | 54 | S7_M03 | 0.429854 | 0.700201 | 0.242212 | -0.092247 | 0.336277 | 0.127198 | 1 |
| oc_pct_clean | Excl_All_Top3_Rem475 | 471 | 475 | 54 | S6_D01_oc_pct_clean | 0.432076 | 0.713941 | 0.212180 | -0.068561 | 0.344245 | 0.133558 | 2 |
| oc_pct_clean | Excl_All_Top3_Rem475 | 471 | 475 | 54 | S7_M05 | 0.441490 | 0.738329 | 0.157437 | -0.103163 | 0.345444 | 0.147528 | 3 |
| oc_pct_clean | Excl_All_Top3_Rem475 | 471 | 475 | 54 | S1_ridge_oc_pct_clean | 0.465092 | 0.758403 | 0.110997 | -0.085469 | 0.397573 | 0.141145 | 4 |
| oc_pct_clean | Excl_All_Top3_Rem475 | 471 | 475 | 54 | S5_A10_random_forest_oc_pct_clean | 0.504616 | 0.765681 | 0.093853 | -0.001633 | 0.378479 | 0.173715 | 5 |
| oc_pct_clean | Excl_Dom1_ind7755_50km_74_80_n189 | 189 | 757 | 56 | S7_M05 | 0.333087 | 0.600435 | 0.158759 | -0.058525 | 0.338627 | 0.039124 | 1 |
| oc_pct_clean | Excl_Dom1_ind7755_50km_74_80_n189 | 189 | 757 | 56 | S6_D01_oc_pct_clean | 0.334683 | 0.585515 | 0.200048 | -0.032742 | 0.338019 | 0.036165 | 2 |
| oc_pct_clean | Excl_Dom1_ind7755_50km_74_80_n189 | 189 | 757 | 56 | S7_M03 | 0.342291 | 0.579217 | 0.217163 | -0.076921 | 0.331547 | 0.039636 | 3 |
| oc_pct_clean | Excl_Dom1_ind7755_50km_74_80_n189 | 189 | 757 | 56 | S1_ridge_oc_pct_clean | 0.372536 | 0.624092 | 0.091163 | -0.000799 | 0.391486 | 0.048589 | 4 |
| oc_pct_clean | Excl_Dom1_ind7755_50km_74_80_n189 | 189 | 757 | 56 | S5_A10_random_forest_oc_pct_clean | 0.380260 | 0.623916 | 0.091678 | 0.027631 | 0.371246 | 0.049359 | 5 |
| oc_pct_clean | Excl_Dom2_ind7755_50km_101_83_n168 | 168 | 778 | 56 | S6_D01_oc_pct_clean | 0.325477 | 0.575800 | 0.204212 | -0.066804 | 0.337661 | 0.026959 | 1 |
| oc_pct_clean | Excl_Dom2_ind7755_50km_101_83_n168 | 168 | 778 | 56 | S7_M05 | 0.328675 | 0.592396 | 0.157678 | -0.074230 | 0.338700 | 0.034712 | 2 |
| oc_pct_clean | Excl_Dom2_ind7755_50km_101_83_n168 | 168 | 778 | 56 | S7_M03 | 0.334193 | 0.570305 | 0.219329 | -0.092217 | 0.331321 | 0.031538 | 3 |
| oc_pct_clean | Excl_Dom2_ind7755_50km_101_83_n168 | 168 | 778 | 56 | S1_ridge_oc_pct_clean | 0.356696 | 0.613269 | 0.097272 | -0.024637 | 0.390719 | 0.032749 | 4 |
| oc_pct_clean | Excl_Dom2_ind7755_50km_101_83_n168 | 168 | 778 | 56 | S5_A10_random_forest_oc_pct_clean | 0.370168 | 0.614491 | 0.093673 | 0.000589 | 0.370963 | 0.039267 | 5 |
| oc_pct_clean | Excl_Dom3_ind7755_50km_97_87_n114 | 114 | 832 | 56 | S7_M03 | 0.309721 | 0.543777 | 0.238765 | -0.075473 | 0.329633 | 0.007065 | 1 |
| oc_pct_clean | Excl_Dom3_ind7755_50km_97_87_n114 | 114 | 832 | 56 | S7_M05 | 0.310132 | 0.569521 | 0.164980 | -0.071844 | 0.337936 | 0.016169 | 2 |
| oc_pct_clean | Excl_Dom3_ind7755_50km_97_87_n114 | 114 | 832 | 56 | S6_D01_oc_pct_clean | 0.316655 | 0.555841 | 0.204612 | -0.046071 | 0.337796 | 0.018136 | 3 |
| oc_pct_clean | Excl_Dom3_ind7755_50km_97_87_n114 | 114 | 832 | 56 | S1_ridge_oc_pct_clean | 0.329695 | 0.586950 | 0.113090 | -0.022725 | 0.388760 | 0.005749 | 4 |
| oc_pct_clean | Excl_Dom3_ind7755_50km_97_87_n114 | 114 | 832 | 56 | S5_A10_random_forest_oc_pct_clean | 0.348449 | 0.590131 | 0.103451 | 0.002978 | 0.370002 | 0.017548 | 5 |
| ph_clean | Cohort_A_all | 0 | 948 | 59 | S4_opt_xgboost_ph_clean | 0.543347 | 0.678868 | 0.601907 | -0.033310 | 0.729054 | 0.000631 | 1 |
| ph_clean | Cohort_A_all | 0 | 948 | 59 | S7_M05 | 0.552206 | 0.718849 | 0.553637 | -0.126301 | 0.757910 | 0.001705 | 2 |
| ph_clean | Cohort_A_all | 0 | 948 | 59 | S6_D01_ph_clean | 0.561949 | 0.724086 | 0.547109 | 0.057394 | 0.762473 | 0.000923 | 3 |
| ph_clean | Cohort_A_all | 0 | 948 | 59 | S6_D05_moddrop15_ph_clean | 0.567045 | 0.724027 | 0.547182 | -0.047660 | 0.778523 | 0.000870 | 4 |
| ph_clean | Cohort_A_all | 0 | 948 | 59 | S7_M03 | 0.618444 | 0.795965 | 0.452730 | -0.051860 | 0.770252 | 0.002200 | 5 |
| ph_clean | Cohort_C_land | 0 | 946 | 57 | S4_opt_xgboost_ph_clean | 0.542717 | 0.678318 | 0.603048 | -0.032694 | 0.725101 | 0.000000 | 1 |
| ph_clean | Cohort_C_land | 0 | 946 | 57 | S7_M05 | 0.550501 | 0.716223 | 0.557444 | -0.123696 | 0.736828 | 0.000000 | 2 |
| ph_clean | Cohort_C_land | 0 | 946 | 57 | S6_D01_ph_clean | 0.561025 | 0.722833 | 0.549238 | 0.059626 | 0.754184 | 0.000000 | 3 |
| ph_clean | Cohort_C_land | 0 | 946 | 57 | S6_D05_moddrop15_ph_clean | 0.566175 | 0.722675 | 0.549435 | -0.045692 | 0.771510 | 0.000000 | 4 |
| ph_clean | Cohort_C_land | 0 | 946 | 57 | S7_M03 | 0.616243 | 0.792579 | 0.458054 | -0.048462 | 0.739063 | 0.000000 | 5 |
| ph_clean | Excl_All_Top3_Rem475 | 471 | 475 | 54 | S4_opt_xgboost_ph_clean | 0.632399 | 0.794779 | 0.378536 | -0.113124 | 0.738878 | 0.089682 | 1 |
| ph_clean | Excl_All_Top3_Rem475 | 471 | 475 | 54 | S7_M05 | 0.640474 | 0.837280 | 0.310294 | -0.076983 | 0.752715 | 0.089973 | 2 |
| ph_clean | Excl_All_Top3_Rem475 | 471 | 475 | 54 | S6_D05_moddrop15_ph_clean | 0.652495 | 0.830575 | 0.321295 | -0.072937 | 0.786513 | 0.086320 | 3 |
| ph_clean | Excl_All_Top3_Rem475 | 471 | 475 | 54 | S6_D01_ph_clean | 0.666250 | 0.845895 | 0.296028 | 0.008894 | 0.769871 | 0.105225 | 4 |
| ph_clean | Excl_All_Top3_Rem475 | 471 | 475 | 54 | S7_M03 | 0.671425 | 0.869576 | 0.256060 | -0.019387 | 0.747520 | 0.055182 | 5 |
| ph_clean | Excl_Dom1_ind7755_50km_74_80_n189 | 189 | 757 | 56 | S7_M05 | 0.581219 | 0.752689 | 0.520265 | -0.126082 | 0.742353 | 0.030718 | 1 |
| ph_clean | Excl_Dom1_ind7755_50km_74_80_n189 | 189 | 757 | 56 | S4_opt_xgboost_ph_clean | 0.586654 | 0.724933 | 0.554994 | -0.010000 | 0.731501 | 0.043937 | 2 |
| ph_clean | Excl_Dom1_ind7755_50km_74_80_n189 | 189 | 757 | 56 | S6_D01_ph_clean | 0.590891 | 0.754588 | 0.517842 | 0.117745 | 0.759769 | 0.029866 | 3 |
| ph_clean | Excl_Dom1_ind7755_50km_74_80_n189 | 189 | 757 | 56 | S6_D05_moddrop15_ph_clean | 0.617796 | 0.772368 | 0.494853 | -0.038640 | 0.778869 | 0.051621 | 4 |
| ph_clean | Excl_Dom1_ind7755_50km_74_80_n189 | 189 | 757 | 56 | S7_M03 | 0.670983 | 0.844672 | 0.395847 | -0.035665 | 0.745172 | 0.054739 | 5 |
| ph_clean | Excl_Dom2_ind7755_50km_101_83_n168 | 168 | 778 | 56 | S7_M05 | 0.548230 | 0.729680 | 0.506981 | -0.051444 | 0.739968 | -0.002271 | 1 |
| ph_clean | Excl_Dom2_ind7755_50km_101_83_n168 | 168 | 778 | 56 | S4_opt_xgboost_ph_clean | 0.570589 | 0.713201 | 0.528998 | -0.004113 | 0.730663 | 0.027872 | 2 |
| ph_clean | Excl_Dom2_ind7755_50km_101_83_n168 | 168 | 778 | 56 | S6_D05_moddrop15_ph_clean | 0.579621 | 0.750164 | 0.478912 | 0.019064 | 0.776289 | 0.013446 | 3 |
| ph_clean | Excl_Dom2_ind7755_50km_101_83_n168 | 168 | 778 | 56 | S6_D01_ph_clean | 0.603002 | 0.767679 | 0.454295 | 0.050002 | 0.761104 | 0.041977 | 4 |
| ph_clean | Excl_Dom2_ind7755_50km_101_83_n168 | 168 | 778 | 56 | S7_M03 | 0.615106 | 0.807601 | 0.396062 | 0.063081 | 0.741163 | -0.001138 | 5 |
| ph_clean | Excl_Dom3_ind7755_50km_97_87_n114 | 114 | 832 | 56 | S4_opt_xgboost_ph_clean | 0.527878 | 0.673169 | 0.576513 | -0.125988 | 0.726424 | -0.014839 | 1 |
| ph_clean | Excl_Dom3_ind7755_50km_97_87_n114 | 114 | 832 | 56 | S6_D01_ph_clean | 0.554673 | 0.726301 | 0.507026 | -0.013217 | 0.756805 | -0.006352 | 2 |
| ph_clean | Excl_Dom3_ind7755_50km_97_87_n114 | 114 | 832 | 56 | S6_D05_moddrop15_ph_clean | 0.555916 | 0.715884 | 0.521066 | -0.128216 | 0.773840 | -0.010259 | 3 |
| ph_clean | Excl_Dom3_ind7755_50km_97_87_n114 | 114 | 832 | 56 | S7_M05 | 0.576042 | 0.743917 | 0.482822 | -0.162418 | 0.743484 | 0.025541 | 4 |
| ph_clean | Excl_Dom3_ind7755_50km_97_87_n114 | 114 | 832 | 56 | S7_M03 | 0.599006 | 0.775350 | 0.438193 | -0.147810 | 0.739010 | -0.017237 | 5 |

## 3. Leave-One-Block-Out (LOBO) Descriptive Stability Across All `57` Land Blocks
| target_name | model_id | lobo_mae_min | lobo_mae_max | lobo_delta_mae_min | lobo_delta_mae_max | lobo_rank_min | lobo_rank_max | lobo_bw_mae_min | lobo_bw_mae_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| oc_pct_clean | S1_ridge_oc_pct_clean | 0.250995 | 0.372536 | -0.072951 | 0.048589 | 4 | 5 | 0.349608 | 0.393788 |
| oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 0.257295 | 0.380260 | -0.073606 | 0.049359 | 4 | 5 | 0.334490 | 0.373564 |
| oc_pct_clean | S6_D01_oc_pct_clean | 0.231353 | 0.334683 | -0.067165 | 0.036165 | 1 | 3 | 0.305114 | 0.340312 |
| oc_pct_clean | S7_M03 | 0.242524 | 0.342291 | -0.060131 | 0.039636 | 1 | 3 | 0.301570 | 0.333997 |
| oc_pct_clean | S7_M05 | 0.220839 | 0.333087 | -0.073124 | 0.039124 | 1 | 2 | 0.302822 | 0.340696 |
| ph_clean | S4_opt_xgboost_ph_clean | 0.527358 | 0.586654 | -0.015359 | 0.043937 | 1 | 2 | 0.692841 | 0.737991 |
| ph_clean | S6_D01_ph_clean | 0.542242 | 0.603002 | -0.018783 | 0.041977 | 2 | 4 | 0.721692 | 0.767152 |
| ph_clean | S6_D05_moddrop15_ph_clean | 0.547610 | 0.617796 | -0.018565 | 0.051621 | 3 | 4 | 0.733753 | 0.784257 |
| ph_clean | S7_M03 | 0.596130 | 0.670983 | -0.020114 | 0.054739 | 5 | 5 | 0.699997 | 0.751512 |
| ph_clean | S7_M05 | 0.532624 | 0.581219 | -0.017877 | 0.030718 | 1 | 4 | 0.697270 | 0.749890 |

## 4. State-Level Descriptive Coverage (`20` States/UTs — Small States Cannot Support Standalone Claims)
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