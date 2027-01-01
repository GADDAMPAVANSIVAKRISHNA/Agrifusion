# AgriFusion Phase 7 Step 5 — Unified Multitask Architecture Statistical Assessment (`S7_M03` vs `S7_M05`)

> **Architectural Attribution Caution:** `S7_M03` (`54,405` params, `262.5 KB`) is a **shared 1D Temporal CNN** without cross-task attention or modality dropout, whereas `S7_M05` (`88,709` params, `405.5 KB`) adds **bidirectional cross-task attention AND `p=0.15` modality dropout AND `+34,304` extra parameters (`+63.1%` capacity)**. Differences between `S7_M05` and `S7_M03` reflect this **combined package** and MUST NOT be attributed solely to cross-task attention.

## 1. Runtime & Artifact Footprint (Verified Stage A CPU Timings, `n=948`)
- **`S7_M03`:** `54405` trainable params, `262.5 KB` bundle, `150.21 ms` batch (`158.44 µs`/record).
- **`S7_M05`:** `88709` trainable params, `405.5 KB` bundle, `106.94 ms` batch (`112.81 µs`/record).

## 2. Separate Physical-Head Metrics with `95%` Spatial Block-Bootstrap CIs (`Cohort A` & `Cohort C`)
| cohort_id | target_name | model_id | metric | point_estimate | ci_95_lower | ci_95_upper | bootstrap_se |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cohort_A | oc_pct_clean | S7_M03 | equal_block_weighted_mae | 0.328902 | 0.262396 | 0.411974 | 0.039356 |
| Cohort_A | oc_pct_clean | S7_M05 | equal_block_weighted_mae | 0.334727 | 0.263507 | 0.426582 | 0.042309 |
| Cohort_A | oc_pct_clean | S7_M03 | mae | 0.302750 | 0.203386 | 0.509939 | 0.080507 |
| Cohort_A | oc_pct_clean | S7_M05 | mae | 0.294027 | 0.187965 | 0.543173 | 0.093628 |
| Cohort_A | oc_pct_clean | S7_M03 | mean_bias_pred_minus_true | -0.077828 | -0.259913 | 0.081503 | 0.087003 |
| Cohort_A | oc_pct_clean | S7_M05 | mean_bias_pred_minus_true | -0.058823 | -0.281413 | 0.095259 | 0.098773 |
| Cohort_A | oc_pct_clean | S7_M03 | r2 | 0.219204 | -0.366551 | 0.303613 | 0.188524 |
| Cohort_A | oc_pct_clean | S7_M05 | r2 | 0.164203 | -0.034563 | 0.332276 | 0.096569 |
| Cohort_A | oc_pct_clean | S7_M03 | rmse | 0.524030 | 0.286989 | 0.877332 | 0.164621 |
| Cohort_A | oc_pct_clean | S7_M05 | rmse | 0.542173 | 0.264693 | 0.951628 | 0.199691 |
| Cohort_A | ph_clean | S7_M03 | equal_block_weighted_mae | 0.770252 | 0.613675 | 0.930924 | 0.083282 |
| Cohort_A | ph_clean | S7_M05 | equal_block_weighted_mae | 0.757910 | 0.603855 | 0.921159 | 0.082526 |
| Cohort_A | ph_clean | S7_M03 | mae | 0.618444 | 0.513106 | 0.752632 | 0.059387 |
| Cohort_A | ph_clean | S7_M05 | mae | 0.552206 | 0.471401 | 0.670744 | 0.052317 |
| Cohort_A | ph_clean | S7_M03 | mean_bias_pred_minus_true | -0.051860 | -0.325191 | 0.256605 | 0.148655 |
| Cohort_A | ph_clean | S7_M05 | mean_bias_pred_minus_true | -0.126301 | -0.319941 | 0.080288 | 0.101929 |
| Cohort_A | ph_clean | S7_M03 | r2 | 0.452730 | 0.064867 | 0.570865 | 0.134067 |
| Cohort_A | ph_clean | S7_M05 | r2 | 0.553637 | 0.144043 | 0.668568 | 0.138386 |
| Cohort_A | ph_clean | S7_M03 | rmse | 0.795965 | 0.680438 | 0.959506 | 0.068895 |
| Cohort_A | ph_clean | S7_M05 | rmse | 0.718849 | 0.622142 | 0.870637 | 0.062212 |
| Cohort_C | oc_pct_clean | S7_M03 | equal_block_weighted_mae | 0.328255 | 0.252857 | 0.414435 | 0.042973 |
| Cohort_C | oc_pct_clean | S7_M05 | equal_block_weighted_mae | 0.335095 | 0.257115 | 0.433113 | 0.046286 |
| Cohort_C | oc_pct_clean | S7_M03 | mae | 0.302655 | 0.203425 | 0.534514 | 0.083803 |
| Cohort_C | oc_pct_clean | S7_M05 | mae | 0.293963 | 0.185456 | 0.569629 | 0.095946 |
| Cohort_C | oc_pct_clean | S7_M03 | mean_bias_pred_minus_true | -0.078726 | -0.274791 | 0.064117 | 0.085107 |
| Cohort_C | oc_pct_clean | S7_M05 | mean_bias_pred_minus_true | -0.059633 | -0.302303 | 0.090457 | 0.097917 |
| Cohort_C | oc_pct_clean | S7_M03 | r2 | 0.218946 | -0.300623 | 0.304177 | 0.174640 |
| Cohort_C | oc_pct_clean | S7_M05 | r2 | 0.163801 | -0.037430 | 0.338084 | 0.092772 |
| Cohort_C | oc_pct_clean | S7_M03 | rmse | 0.524326 | 0.284273 | 0.900926 | 0.167215 |
| Cohort_C | oc_pct_clean | S7_M05 | rmse | 0.542520 | 0.258662 | 0.982352 | 0.201158 |
| Cohort_C | ph_clean | S7_M03 | equal_block_weighted_mae | 0.739063 | 0.594312 | 0.904057 | 0.079555 |
| Cohort_C | ph_clean | S7_M05 | equal_block_weighted_mae | 0.736828 | 0.593007 | 0.905053 | 0.079851 |
| Cohort_C | ph_clean | S7_M03 | mae | 0.616243 | 0.519494 | 0.743545 | 0.055840 |
| Cohort_C | ph_clean | S7_M05 | mae | 0.550501 | 0.466393 | 0.672700 | 0.051120 |
| Cohort_C | ph_clean | S7_M03 | mean_bias_pred_minus_true | -0.048462 | -0.319129 | 0.268670 | 0.150663 |
| Cohort_C | ph_clean | S7_M05 | mean_bias_pred_minus_true | -0.123696 | -0.313599 | 0.094934 | 0.104447 |
| Cohort_C | ph_clean | S7_M03 | r2 | 0.458054 | 0.054507 | 0.572008 | 0.135142 |
| Cohort_C | ph_clean | S7_M05 | r2 | 0.557444 | 0.126595 | 0.682783 | 0.139236 |
| Cohort_C | ph_clean | S7_M03 | rmse | 0.792579 | 0.683607 | 0.951602 | 0.065103 |
| Cohort_C | ph_clean | S7_M05 | rmse | 0.716223 | 0.616677 | 0.861123 | 0.060729 |

## 3. Pre-Registered Secondary Comparisons `S2a` (pH) & `S2b` (OC): `S7_M05 − S7_M03`
| cohort_id | comp_id | target_name | mae_a | mae_b | observed_delta_mae_a_minus_b | paired_ci_95_lower | paired_ci_95_upper | raw_p_block_signflip_perm | raw_p_bw_signflip_perm | holm_adjusted_p_family | statistical_decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cohort_A | S2a | ph_clean | 0.552206 | 0.618444 | -0.066238 | -0.166182 | 0.011650 | 0.172083 | 0.775322 | 0.688331 | Statistically Inconclusive (Cannot Reject H0) |
| Cohort_A | S2b | oc_pct_clean | 0.294027 | 0.302750 | -0.008723 | -0.045334 | 0.037890 | 0.665133 | 0.657934 | 0.765823 | Statistically Inconclusive (Cannot Reject H0) |
| Cohort_C | S2a | ph_clean | 0.550501 | 0.616243 | -0.065743 | -0.167916 | 0.013868 | 0.182282 | 0.958104 | 0.729127 | Statistically Inconclusive (Cannot Reject H0) |
| Cohort_C | S2b | oc_pct_clean | 0.293963 | 0.302655 | -0.008693 | -0.041547 | 0.037841 | 0.673033 | 0.607739 | 0.825517 | Statistically Inconclusive (Cannot Reject H0) |
| Cohort_B | S2a | ph_clean | 0.545266 | 0.609992 | -0.064726 | -0.167562 | 0.018393 | 0.227377 | 0.892111 | 0.909509 | Statistically Inconclusive (Cannot Reject H0) |
| Cohort_B | S2b | oc_pct_clean | 0.296525 | 0.305894 | -0.009369 | -0.043730 | 0.041116 | 0.650535 | 0.542746 | 1.000000 | Statistically Inconclusive (Cannot Reject H0) |

## 4. Genuine Missing-Modality Landsites (`n=27`) — Exploratory Comparison
| comp_id | target_name | mae_a | mae_b | observed_delta_mae_a_minus_b | paired_ci_95_lower | paired_ci_95_upper | raw_p_block_signflip_perm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXPL_INC1 | ph_clean | 0.728680 | 0.829014 | -0.100333 | -0.154571 | 0.024469 | 0.249375 |
| EXPL_INC2 | ph_clean | 0.725869 | 0.829014 | -0.103145 | -0.164585 | 0.022044 | 0.249375 |
| EXPL_INC3 | oc_pct_clean | 0.206755 | 0.192425 | 0.014330 | -0.041475 | 0.037127 | 0.494451 |

## 5. Key Synthesis
- No combined unitless pH+OC scalar accuracy score is created; pH units and OC percentage points remain separate throughout.
- Step 8 formal model selection remains untouched pending Phase 7 Step 6 synthesis.