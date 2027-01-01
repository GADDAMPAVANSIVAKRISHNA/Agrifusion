# AgriFusion Phase 7 Step 4 — Observed Confirmatory Model Comparison

> **Protocol Guardrail:** These rankings reflect observed descriptive confirmatory performance ONLY. Formal Step 8 model selection (`AGRIFUSION_FINAL_MODEL_REGISTRY.json`) is NOT modified in Phase 7 Step 4, and formal paired statistical hypothesis tests (spatial block-bootstrap + Holm adjustment) are deferred to Phase 7 Step 5.

## 1. Soil pH — Registered Primary Cohort A (`n=948`, `59` Blocks)
| model_id | role_label | n_samples | mae | rmse | r2 | mean_bias_pred_minus_true | median_ae | p90_ae | pred_obs_std_ratio | block_weighted_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S4_opt_xgboost_ph_clean | Recommended Soil pH Model | 948 | 0.543347 | 0.678868 | 0.601907 | -0.033310 | 0.453105 | 1.119419 | 0.831335 | 0.729054 |
| S7_M05 | Recommended Missing-Modality Fallback Multitask Model | 948 | 0.552206 | 0.718849 | 0.553637 | -0.126301 | 0.449769 | 1.138156 | 0.996439 | 0.757910 |
| S6_D01_ph_clean | Recommended Ultra-Lightweight Static Model (Soil pH) | 948 | 0.561949 | 0.724086 | 0.547109 | 0.057394 | 0.443884 | 1.168954 | 0.811602 | 0.762473 |
| S6_D05_moddrop15_ph_clean | Recommended Missing-Modality Fallback Single-Target Model (pH) | 948 | 0.567045 | 0.724027 | 0.547182 | -0.047660 | 0.456855 | 1.173922 | 0.922113 | 0.778523 |
| S7_M03 | Recommended Unified Multitask Research Model | 948 | 0.618444 | 0.795965 | 0.452730 | -0.051860 | 0.485802 | 1.260737 | 0.985665 | 0.770252 |

## 2. Soil pH — Geographically Valid Terrestrial Cohort C (`n=946`, `57` Blocks)
| model_id | n_samples | n_blocks | mae | rmse | r2 | mean_bias_pred_minus_true | block_weighted_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S4_opt_xgboost_ph_clean | 946 | 57 | 0.542717 | 0.678318 | 0.603048 | -0.032694 | 0.725101 |
| S7_M05 | 946 | 57 | 0.550501 | 0.716223 | 0.557444 | -0.123696 | 0.736828 |
| S6_D01_ph_clean | 946 | 57 | 0.561025 | 0.722833 | 0.549238 | 0.059626 | 0.754184 |
| S6_D05_moddrop15_ph_clean | 946 | 57 | 0.566175 | 0.722675 | 0.549435 | -0.045692 | 0.771510 |
| S7_M03 | 946 | 57 | 0.616243 | 0.792579 | 0.458054 | -0.048462 | 0.739063 |

## 3. Organic Carbon — Registered Primary Cohort A (`n=948`, `59` Blocks)
| model_id | role_label | n_samples | mae | rmse | r2 | mean_bias_pred_minus_true | median_ae | p90_ae | pred_obs_std_ratio | block_weighted_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S7_M05 | Recommended Missing-Modality Fallback Multitask Model | 948 | 0.294027 | 0.542173 | 0.164203 | -0.058823 | 0.167837 | 0.557699 | 0.388203 | 0.334727 |
| S6_D01_oc_pct_clean | Recommended Soil Organic Carbon Model (Research DL) | 948 | 0.298750 | 0.530255 | 0.200545 | -0.042663 | 0.181382 | 0.570096 | 0.445040 | 0.337277 |
| S7_M03 | Recommended Unified Multitask Research Model | 948 | 0.302750 | 0.524030 | 0.219204 | -0.077828 | 0.183475 | 0.655339 | 0.473211 | 0.328902 |
| S1_ridge_oc_pct_clean | Recommended Linear Interpretable Baseline (Soil OC) | 948 | 0.324984 | 0.564542 | 0.093814 | 0.000108 | 0.209129 | 0.586363 | 0.488456 | 0.401415 |
| S5_A10_random_forest_oc_pct_clean | Recommended Unbiased Tree Calibration Companion (Soil OC & Zero-Satellite pH) | 948 | 0.330880 | 0.562619 | 0.099977 | 0.013666 | 0.204696 | 0.592690 | 0.349682 | 0.365506 |

## 4. Organic Carbon — Geographically Valid Terrestrial Cohort C (`n=946`, `57` Blocks)
| model_id | n_samples | n_blocks | mae | rmse | r2 | mean_bias_pred_minus_true | block_weighted_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S7_M05 | 946 | 57 | 0.293963 | 0.542520 | 0.163801 | -0.059633 | 0.335095 |
| S6_D01_oc_pct_clean | 946 | 57 | 0.298519 | 0.530469 | 0.200535 | -0.043617 | 0.334784 |
| S7_M03 | 946 | 57 | 0.302655 | 0.524326 | 0.218946 | -0.078726 | 0.328255 |
| S1_ridge_oc_pct_clean | 946 | 57 | 0.323947 | 0.563549 | 0.097719 | 0.001014 | 0.386887 |
| S5_A10_random_forest_oc_pct_clean | 946 | 57 | 0.330901 | 0.563007 | 0.099452 | 0.013017 | 0.367070 |

## 5. Key Comparative Observations (Descriptive Only — Step 5 Hypothesis Tests Pending)
- **Soil pH:** Step 8 primary recommended model `S4_opt_xgboost_ph_clean` achieved the lowest sample-weighted MAE (`0.543347`, RMSE `0.678868`, R² `0.601907`) and lowest equal-block-weighted MAE (`0.729054` Cohort A / `0.725101` Cohort C). `S7_M05` ranked second in sample-weighted MAE (`0.552206`, gap `+0.008859`), outperforming non-dropout `S7_M03` (`0.618444`) and `S6_D01` (`0.561949`).
- **Organic Carbon:** Metric rankings split cleanly by weighting and error scale: `S7_M05` achieved the lowest sample-weighted MAE (`0.294027` Cohort A / `0.293963` Cohort C), closely followed by Step 8 recommended single-target `S6_D01_oc_pct_clean` (`0.298750`, `+0.004723`) and `S7_M03` (`0.302750`). Conversely, `S7_M03` achieved the best Cohort A RMSE (`0.524030`), R² (`0.219204`), and equal-block-weighted MAE (`0.328902` vs `0.334727` `S7_M05` and `0.337277` `S6_D01`). Both tree/linear baselines (`S1_ridge` `0.324984`, `S5_A10_RF` `0.330880`) trailed DL models on sample-weighted MAE cleanly while maintaining near-zero mean bias (`+0.0001` / `+0.0137`).
- **Dual-Head Multitask Note:** No arbitrary combined pH + OC scalar accuracy was computed; each head is reported in its native physical units.