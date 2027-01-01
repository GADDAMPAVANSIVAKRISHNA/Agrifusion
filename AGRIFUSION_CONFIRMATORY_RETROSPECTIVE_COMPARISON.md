# AgriFusion Phase 7 Step 4 — Separated Multi-Stage Evaluation Comparison

> **Scientific Integrity Notice:** The four stages below evaluate strictly non-identical geographical datasets (`n=7,000` 5-fold Spatial CV; `n=1,500` Dev Validation; `n=1,500` Exposed Retrospective Test; `n=948`/`946` Confirmatory SHC-SLUSI Independent Geographical Holdout). Historical numbers are copied verbatim from `AGRIFUSION_FINAL_MODEL_COMPARISON.csv` and never overwritten.

## 1. Stage 1 — Training 5-Fold Spatial Cross-Validation (`n=7,000` Dev Pool)
| model_id | target_name | dev_cv_mae | dev_cv_rmse | dev_cv_r2 |
| --- | --- | --- | --- | --- |
| S7_M05 | oc_pct_clean | 0.274693 | 0.517036 | 0.116957 |
| S6_D01_oc_pct_clean | oc_pct_clean | 0.275123 | 0.518852 | 0.110215 |
| S7_M03 | oc_pct_clean | 0.276484 | 0.518790 | 0.111481 |
| S1_ridge_oc_pct_clean | oc_pct_clean | 0.295738 | 0.522295 | 0.095918 |
| S5_A10_random_forest_oc_pct_clean | oc_pct_clean | 0.277044 | 0.506185 | 0.153954 |
| S4_opt_xgboost_ph_clean | ph_clean | 0.543265 | 0.710853 | 0.569640 |
| S7_M05 | ph_clean | 0.576112 | 0.761579 | 0.505635 |
| S6_D01_ph_clean | ph_clean | 0.570342 | 0.758924 | 0.509669 |
| S6_D05_moddrop15_ph_clean | ph_clean | N/A | N/A | N/A |
| S7_M03 | ph_clean | 0.579525 | 0.773531 | 0.490542 |

## 2. Stage 2 — Development Validation Set (`n=1,500` Internal Spatial Split)
| model_id | target_name | dev_val_mae | dev_val_rmse | dev_val_r2 | dev_val_bias |
| --- | --- | --- | --- | --- | --- |
| S7_M05 | oc_pct_clean | 0.248365 | 0.395732 | 0.171083 | -0.036222 |
| S6_D01_oc_pct_clean | oc_pct_clean | 0.243548 | 0.391369 | 0.189260 | -0.041447 |
| S7_M03 | oc_pct_clean | 0.244493 | 0.392175 | 0.185919 | -0.048621 |
| S1_ridge_oc_pct_clean | oc_pct_clean | 0.274135 | 0.409557 | 0.112156 | 0.011921 |
| S5_A10_random_forest_oc_pct_clean | oc_pct_clean | 0.256061 | 0.395384 | 0.172543 | 0.003011 |
| S4_opt_xgboost_ph_clean | ph_clean | 0.518648 | 0.678400 | 0.436776 | -0.097969 |
| S7_M05 | ph_clean | 0.548034 | 0.723788 | 0.358891 | -0.068047 |
| S6_D01_ph_clean | ph_clean | 0.545519 | 0.722565 | 0.361055 | -0.033291 |
| S6_D05_moddrop15_ph_clean | ph_clean | 0.540521 | 0.706411 | 0.389304 | N/A |
| S7_M03 | ph_clean | 0.534672 | 0.701343 | 0.398036 | -0.032743 |

## 3. Stage 3 — Previously Exposed Retrospective Held-Out Test (`n=1,500`, Exposed 2026-12-17)
| model_id | target_name | retrospective_test_mae | retrospective_test_rmse | retrospective_test_r2 | retrospective_test_bias |
| --- | --- | --- | --- | --- | --- |
| S7_M05 | oc_pct_clean | 0.227998 | 0.333665 | 0.159087 | -0.005390 |
| S6_D01_oc_pct_clean | oc_pct_clean | 0.228229 | 0.339562 | 0.129105 | -0.015662 |
| S7_M03 | oc_pct_clean | 0.225146 | 0.340250 | 0.125571 | -0.025590 |
| S1_ridge_oc_pct_clean | oc_pct_clean | 0.261733 | 0.358985 | 0.026624 | 0.046550 |
| S5_A10_random_forest_oc_pct_clean | oc_pct_clean | 0.238250 | 0.341413 | 0.119581 | 0.029285 |
| S4_opt_xgboost_ph_clean | ph_clean | 0.480112 | 0.622822 | 0.531595 | -0.043401 |
| S7_M05 | ph_clean | 0.488448 | 0.641201 | 0.503541 | -0.058072 |
| S6_D01_ph_clean | ph_clean | 0.488652 | 0.649254 | 0.490993 | 0.009263 |
| S6_D05_moddrop15_ph_clean | ph_clean | 0.503976 | 0.659858 | 0.474230 | -0.092215 |
| S7_M03 | ph_clean | 0.470312 | 0.621128 | 0.534139 | -0.028423 |

## 4. Stage 4 — New Independent Geographical Confirmatory Dataset (`Cohort A n=948`, `2026-12-19`)
| model_id | target_name | mae | rmse | r2 | mean_bias_pred_minus_true | block_weighted_mae | delta_conf_minus_val_mae | delta_conf_minus_retro_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S7_M05 | oc_pct_clean | 0.294027 | 0.542173 | 0.164203 | -0.058823 | 0.334727 | 0.045662 | 0.066029 |
| S6_D01_oc_pct_clean | oc_pct_clean | 0.298750 | 0.530255 | 0.200545 | -0.042663 | 0.337277 | 0.055202 | 0.070521 |
| S7_M03 | oc_pct_clean | 0.302750 | 0.524030 | 0.219204 | -0.077828 | 0.328902 | 0.058256 | 0.077603 |
| S1_ridge_oc_pct_clean | oc_pct_clean | 0.324984 | 0.564542 | 0.093814 | 0.000108 | 0.401415 | 0.050849 | 0.063250 |
| S5_A10_random_forest_oc_pct_clean | oc_pct_clean | 0.330880 | 0.562619 | 0.099977 | 0.013666 | 0.365506 | 0.074819 | 0.092630 |
| S4_opt_xgboost_ph_clean | ph_clean | 0.543347 | 0.678868 | 0.601907 | -0.033310 | 0.729054 | 0.024699 | 0.063236 |
| S7_M05 | ph_clean | 0.552206 | 0.718849 | 0.553637 | -0.126301 | 0.757910 | 0.004171 | 0.063758 |
| S6_D01_ph_clean | ph_clean | 0.561949 | 0.724086 | 0.547109 | 0.057394 | 0.762473 | 0.016429 | 0.073296 |
| S6_D05_moddrop15_ph_clean | ph_clean | 0.567045 | 0.724027 | 0.547182 | -0.047660 | 0.778523 | 0.026524 | 0.063069 |
| S7_M03 | ph_clean | 0.618444 | 0.795965 | 0.452730 | -0.051860 | 0.770252 | 0.083772 | 0.148132 |

## 5. Documented Environmental Drivers of Cross-Stage Differences
- **Target Variance & Acidic/High-OC Shift:** Confirmatory soil pH (`n=948`) spans a wide pH dispersion (`std=1.0765`, `min=4.68`, `max=9.42`, `322` acidic `<6.0` from Meghalaya/Odisha/West Bengal/Andaman) with higher total `obs_std`, which mathematically raises sample-weighted `R²` (`0.6019` for `S4` XGBoost vs `0.4368` Dev Val) even as MAE rises slightly (`+0.0247` sample-weighted; `+0.2104` vs equal-block-weighted `0.7291`!).
- **Organic Carbon Shift:** Confirmatory OC (`mean=0.7528%`, `std=0.5934%`, `max=4.3646%`, `388/948 = 40.9%` `>0.75%`) is substantially more carbon-rich than the development central tendency, increasing Confirmatory OC MAE (`~0.294–0.331` vs `0.244–0.274` Dev Val) and steepening High-OC underprediction bias (`-0.043` to `-0.078` overall vs `-0.31` to `-0.36` on `>0.75%` and `-0.80` to `-0.88` pp on `>=1.00%`).
- **Out-of-Envelope Predictor Shift & Block Concentration:** Step 3 audited `182` Cohort A (`180` Land) points exceeding `|z| > 5` and `471/948` (`49.68%`) clustered inside 3 dense spatial blocks, creating large divergence between sample-weighted MAE (`0.294–0.331` OC, `0.543–0.618` pH) and equal-block-weighted MAE (`0.329–0.401` OC, `0.729–0.779` pH).