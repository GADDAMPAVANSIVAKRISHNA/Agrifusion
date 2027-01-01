# AgriFusion Phase 6 Step 7 — Cross-Task Attention & Parameter-Matched Capacity Ablation Report

## 1. Controlled Ablation & Capacity-Control Comparisons
| target | pair_id | comparison_label | mae_a | mae_b | delta_mae_a_minus_b | ae_ci_95_low | ae_ci_95_high | ae_crosses_zero | ae_holm_p |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ph_clean | M02_vs_M01 | M02 (Static CrossAttn) - M01 (Static MT) | 0.56168 | 0.54591 | 0.01576 | -0.00610 | 0.03619 | True | 1.00000 |
| ph_clean | M03_cap_vs_M03 | M03_cap (Param Ctrl) - M03 (D05 MT) | 0.53032 | 0.53467 | -0.00435 | -0.01590 | 0.00766 | True | 1.00000 |
| ph_clean | M04_vs_M03 | M04 (D05 CrossAttn) - M03 (D05 MT) | 0.56561 | 0.53467 | 0.03093 | 0.01272 | 0.04850 | False | 0.02997 |
| ph_clean | M04_vs_M03_cap | M04 (D05 CrossAttn) - M03_cap (Param Ctrl) | 0.56561 | 0.53032 | 0.03529 | 0.01523 | 0.05497 | False | 0.02997 |
| ph_clean | M05_vs_M04 | M05 (CrossAttn+ModDrop) - M04 (CrossAttn) | 0.54803 | 0.56561 | -0.01757 | -0.03447 | -0.00163 | False | 0.46753 |
| oc_pct_clean | M02_vs_M01 | M02 (Static CrossAttn) - M01 (Static MT) | 0.24024 | 0.24533 | -0.00509 | -0.01089 | 0.00091 | True | 1.00000 |
| oc_pct_clean | M03_cap_vs_M03 | M03_cap (Param Ctrl) - M03 (D05 MT) | 0.24720 | 0.24449 | 0.00271 | -0.00334 | 0.00864 | True | 1.00000 |
| oc_pct_clean | M04_vs_M03 | M04 (D05 CrossAttn) - M03 (D05 MT) | 0.24859 | 0.24449 | 0.00410 | -0.00082 | 0.00930 | True | 1.00000 |
| oc_pct_clean | M04_vs_M03_cap | M04 (D05 CrossAttn) - M03_cap (Param Ctrl) | 0.24859 | 0.24720 | 0.00139 | -0.00542 | 0.00824 | True | 1.00000 |
| oc_pct_clean | M05_vs_M04 | M05 (CrossAttn+ModDrop) - M04 (CrossAttn) | 0.24836 | 0.24859 | -0.00023 | -0.00380 | 0.00351 | True | 1.00000 |

## 2. Non-Trivial Multi-Token Attention Weight Diagnostics (`K=4`, `n=1,446` Complete Validation Rows)
| experiment_id | direction | n_samples | num_tokens | mean_max_weight | max_weight_overall | mean_entropy | uniform_log_k | inter_sample_std |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M02 | ph_to_oc | 1446 | 4 | 0.34632 | 0.65015 | 1.34427 | 1.38629 | 0.05844 |
| M02 | oc_to_ph | 1446 | 4 | 0.34294 | 0.65734 | 1.34388 | 1.38629 | 0.06684 |
| M04 | ph_to_oc | 1446 | 4 | 0.28895 | 0.45187 | 1.37735 | 1.38629 | 0.02651 |
| M04 | oc_to_ph | 1446 | 4 | 0.29926 | 0.45139 | 1.37440 | 1.38629 | 0.03370 |
| M05 | ph_to_oc | 1446 | 4 | 0.27764 | 0.34460 | 1.38222 | 1.38629 | 0.02080 |
| M05 | oc_to_ph | 1446 | 4 | 0.29978 | 0.42983 | 1.37166 | 1.38629 | 0.02995 |
