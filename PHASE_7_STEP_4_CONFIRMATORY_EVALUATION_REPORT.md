# Phase 7 Step 4 — Independent Geographical Confirmatory Evaluation Report

- **Generated (UTC):** `2026-12-19T05:24:11.680230+00:00`
- **Execution Status:** Completed cleanly under strict Two-Stage Isolation (Stage A frozen `2026-12-19T05:19:51.771955+00:00`; First Stage B protected label access `2026-12-19T05:20:18.857102+00:00`).
- **Evaluated Benchmark Status:** **PERMANENTLY EVALUATED** — the 948-sample geographically separated SHC–SLUSI confirmatory dataset (`59` 50 km spatial blocks) has now been scored by frozen Phase 6 models and MUST NOT be treated as an untouched future test dataset in subsequent research steps.

## 1. Pre-Execution & Stage Isolation Audit
- Historical Checksums Verified Pre-Run: Step 1 `26/26`, Step 2 `44/44`, Step 3 `56/56`, Phase 6 Step 8 `37/37`, Selected Bundles & Preprocessors `25/25` (unchanged post-inference).
- Stage A Predictions Frozen & Sealed Prior to Label Access: `9480` primary scalar predictions (`8` bundles, `10` heads x `948`) + sensitivity runs = `33180` total scalar predictions (`0` NaNs, `0` Infs, `0` weight mutations).
- Second Independent Numerical Metric Engine Verification: **`max_abs_diff = 4.263e-14 <= 1e-12`** across all cohorts and subgroups.

## 2. Primary Registered Confirmatory Results — Soil pH (`Cohort A, n=948, 59 Blocks`)
| model_id | n_samples | mae | rmse | r2 | mean_bias_pred_minus_true | median_ae | p90_ae | p95_ae | pred_obs_std_ratio | block_weighted_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S4_opt_xgboost_ph_clean | 948 | 0.543347 | 0.678868 | 0.601907 | -0.033310 | 0.453105 | 1.119419 | 1.339745 | 0.831335 | 0.729054 |
| S7_M05 | 948 | 0.552206 | 0.718849 | 0.553637 | -0.126301 | 0.449769 | 1.138156 | 1.475343 | 0.996439 | 0.757910 |
| S6_D01_ph_clean | 948 | 0.561949 | 0.724086 | 0.547109 | 0.057394 | 0.443884 | 1.168954 | 1.503204 | 0.811602 | 0.762473 |
| S6_D05_moddrop15_ph_clean | 948 | 0.567045 | 0.724027 | 0.547182 | -0.047660 | 0.456855 | 1.173922 | 1.497191 | 0.922113 | 0.778523 |
| S7_M03 | 948 | 0.618444 | 0.795965 | 0.452730 | -0.051860 | 0.485802 | 1.260737 | 1.638088 | 0.985665 | 0.770252 |

## 3. Primary Registered Confirmatory Results — Organic Carbon (`Cohort A, n=948, 59 Blocks`)
| model_id | n_samples | mae | rmse | r2 | mean_bias_pred_minus_true | median_ae | p90_ae | p95_ae | pred_obs_std_ratio | block_weighted_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S7_M05 | 948 | 0.294027 | 0.542173 | 0.164203 | -0.058823 | 0.167837 | 0.557699 | 0.905584 | 0.388203 | 0.334727 |
| S6_D01_oc_pct_clean | 948 | 0.298750 | 0.530255 | 0.200545 | -0.042663 | 0.181382 | 0.570096 | 1.059089 | 0.445040 | 0.337277 |
| S7_M03 | 948 | 0.302750 | 0.524030 | 0.219204 | -0.077828 | 0.183475 | 0.655339 | 0.971171 | 0.473211 | 0.328902 |
| S1_ridge_oc_pct_clean | 948 | 0.324984 | 0.564542 | 0.093814 | 0.000108 | 0.209129 | 0.586363 | 1.010494 | 0.488456 | 0.401415 |
| S5_A10_random_forest_oc_pct_clean | 948 | 0.330880 | 0.562619 | 0.099977 | 0.013666 | 0.204696 | 0.592690 | 0.845920 | 0.349682 | 0.365506 |

## 4. Geographically Validated Land-Only Sensitivity (`Cohort C, n=946, 57 Blocks`)
| target_name | model_id | n_samples | mae | rmse | r2 | mean_bias_pred_minus_true | block_weighted_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oc_pct_clean | S7_M05 | 946 | 0.293963 | 0.542520 | 0.163801 | -0.059633 | 0.335095 |
| oc_pct_clean | S6_D01_oc_pct_clean | 946 | 0.298519 | 0.530469 | 0.200535 | -0.043617 | 0.334784 |
| oc_pct_clean | S7_M03 | 946 | 0.302655 | 0.524326 | 0.218946 | -0.078726 | 0.328255 |
| oc_pct_clean | S1_ridge_oc_pct_clean | 946 | 0.323947 | 0.563549 | 0.097719 | 0.001014 | 0.386887 |
| oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 946 | 0.330901 | 0.563007 | 0.099452 | 0.013017 | 0.367070 |
| ph_clean | S4_opt_xgboost_ph_clean | 946 | 0.542717 | 0.678318 | 0.603048 | -0.032694 | 0.725101 |
| ph_clean | S7_M05 | 946 | 0.550501 | 0.716223 | 0.557444 | -0.123696 | 0.736828 |
| ph_clean | S6_D01_ph_clean | 946 | 0.561025 | 0.722833 | 0.549238 | 0.059626 | 0.754184 |
| ph_clean | S6_D05_moddrop15_ph_clean | 946 | 0.566175 | 0.722675 | 0.549435 | -0.045692 | 0.771510 |
| ph_clean | S7_M03 | 946 | 0.616243 | 0.792579 | 0.458054 | -0.048462 | 0.739063 |

## 5. Unified Multitask Models (`S7_M03` & `S7_M05`) — Separate Physical Heads
| model_id | target_name | n_samples | mae | rmse | r2 | mean_bias_pred_minus_true | param_count_ckpt | inference_batch_seconds | block_weighted_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S7_M03 | oc_pct_clean | 948 | 0.302750 | 0.524030 | 0.219204 | -0.077828 | 54405.000000 | 0.150206 | 0.328902 |
| S7_M03 | ph_clean | 948 | 0.618444 | 0.795965 | 0.452730 | -0.051860 | 54405.000000 | 0.150206 | 0.770252 |
| S7_M05 | oc_pct_clean | 948 | 0.294027 | 0.542173 | 0.164203 | -0.058823 | 88709.000000 | 0.106943 | 0.334727 |
| S7_M05 | ph_clean | 948 | 0.552206 | 0.718849 | 0.553637 | -0.126301 | 88709.000000 | 0.106943 | 0.757910 |

## 6. Key Scientific Findings & Limitations
1. **Model Performance Without Retuning/Calibration:** On Soil pH, frozen Step 8 primary `S4_opt_xgboost_ph_clean` led all pH models numerically (`Cohort A` MAE `0.543347`, R² `0.601907`, equal-block-weighted MAE `0.729054`). On Organic Carbon, `S7_M05` achieved the lowest sample-weighted MAE (`0.294027` vs `S6_D01` `0.298750`), while `S7_M03` achieved the best RMSE (`0.524030`), R² (`0.219204`), and equal-block-weighted MAE (`0.328902`).
2. **Severe Block Concentration (`471/948 = 49.68%` in 3 Blocks):** Sample-weighted MAE masks higher errors across the 54 remaining blocks (`Cohort C`: top-3 pH `0.4523` vs outside `0.6324`; OC `0.1452` vs `0.4415` for `S7_M05`). Equal-block-weighted MAE jumps ~`0.19` pH units and ~`0.03–0.06` OC pp.
3. **High Organic Carbon Underprediction & Variance Compression:** All 5 OC models compress predicted standard deviation (`pred_std/obs_std = 0.35–0.49`) and strongly underpredict `>0.75%` OC (`n=388`, bias `-0.26` to `-0.36`) and `>=1.00%` OC (`n=139`, bias `-0.80` to `-0.88` pp).
4. **Same-Day Exclusion Robustness:** With full `[d-90, d-1]` ERA5-Land (`946/946` complete) and pre-Day-0 fixed satellite sequences, strict temporal sensitivity changes MAE by only `+0.002` to `+0.012` pH units and `<= +0.005` OC pp across fully strict models (`S1_ridge` improves `-0.0008`).
5. **Modality Dropout Verified on Real Outages (`n=27` Land Incomplete):** `S6_D05_moddrop15_ph_clean` (`0.7259`) & `S7_M05` (`0.7287`) substantially beat non-dropout `S7_M03` (`0.8290`).
6. **Formal Step 8 Selection Preserved:** No model weights, hyperparameters, preprocessors, or Step 8 formal model recommendations were changed; formal paired hypothesis tests & spatial Moran's I are queued for Phase 7 Step 5.

## 7. Generated Visualizations (`18` PNG + `18` SVG)
- `services/api/model_development/phase7_step4_output/charts/fig01_confirmatory_ph_mae_comparison.png`
- `services/api/model_development/phase7_step4_output/charts/fig02_confirmatory_ph_rmse_comparison.png`
- `services/api/model_development/phase7_step4_output/charts/fig03_confirmatory_ph_r2_comparison.png`
- `services/api/model_development/phase7_step4_output/charts/fig04_confirmatory_oc_mae_comparison.png`
- `services/api/model_development/phase7_step4_output/charts/fig05_confirmatory_oc_rmse_comparison.png`
- `services/api/model_development/phase7_step4_output/charts/fig06_confirmatory_oc_r2_comparison.png`
- `services/api/model_development/phase7_step4_output/charts/fig07_predicted_vs_observed_ph.png`
- `services/api/model_development/phase7_step4_output/charts/fig08_predicted_vs_observed_oc.png`
- `services/api/model_development/phase7_step4_output/charts/fig09_m03_multitask_scatterplots.png`
- `services/api/model_development/phase7_step4_output/charts/fig10_confirmatory_residual_distributions.png`
- `services/api/model_development/phase7_step4_output/charts/fig11_confirmatory_signed_bias_comparison.png`
- `services/api/model_development/phase7_step4_output/charts/fig12_confirmatory_absolute_error_distributions.png`
- `services/api/model_development/phase7_step4_output/charts/fig13_confirmatory_cumulative_error_cdf.png`
- `services/api/model_development/phase7_step4_output/charts/fig14_dev_vs_retro_vs_confirmatory.png`
- `services/api/model_development/phase7_step4_output/charts/fig15_complete_vs_partial_modality.png`
- `services/api/model_development/phase7_step4_output/charts/fig16_cohort_a_all_vs_cohort_c_land.png`
- `services/api/model_development/phase7_step4_output/charts/fig17_same_day_temporal_sensitivity.png`
- `services/api/model_development/phase7_step4_output/charts/fig18_sample_weighted_vs_block_weighted.png`