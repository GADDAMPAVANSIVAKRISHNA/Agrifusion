# AgriFusion Phase 7 Step 5 — Metric Uncertainty vs Field-Level Prediction Uncertainty & Limitations

## 1. Fundamental Distinction (Performance Uncertainty ≠ Prediction Intervals)
- **Metric-Level Uncertainty Quantified in Step 5:** The `95%` spatial block-bootstrap confidence intervals (`AGRIFUSION_CONFIRMATORY_BOOTSTRAP_CONFIDENCE_INTERVALS.csv`) quantify sampling variability in **population-level evaluation metrics** (`MAE`, `RMSE`, `R²`, `Bias`) across the `59` observed `50 km` spatial blocks. They are **NOT** prediction intervals for an individual farmer's field.
- **Absence of Frozen Individual Prediction-Interval Calibration:** Repository inspection verified that **no frozen, development-only calibrated conformal or quantile prediction-interval model exists** among the `92` saved bundles (`AGRIFUSION_MODEL_DEPLOYMENT_READINESS_REPORT.md` Gate 1 remains Partial Pass).
- **Strict Non-Repurposing Rule:** These `948` confirmatory labels MUST NOT be repurposed to fit conformal quantiles, isotonic/linear recalibration, or variance models. Obtaining valid field-level uncertainty intervals requires an independent held-out calibration dataset in future work (e.g., separate spatial conformal split).
- **No Misleading Confidence Percentages:** No percentage confidence score is fabricated for individual soil predictions.

## 2. Numerical Stability Sensitivity Check (`1,000` Registered vs `5,000` Sensitivity-Only Replicates, Cohort A MAE)
| target_name | model_id | point_estimate_1k | ci_95_lower_1k | ci_95_upper_1k | ci_95_lower_5k | ci_95_upper_5k | bootstrap_se_1k | bootstrap_se_5k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ph_clean | S4_opt_xgboost_ph_clean | 0.543347 | 0.462813 | 0.687732 | 0.461461 | 0.680353 | 0.056999 | 0.055396 |
| ph_clean | S7_M05 | 0.552206 | 0.471401 | 0.670744 | 0.470043 | 0.674559 | 0.052317 | 0.052186 |
| ph_clean | S6_D01_ph_clean | 0.561949 | 0.479833 | 0.717214 | 0.477920 | 0.707468 | 0.060310 | 0.058090 |
| ph_clean | S6_D05_moddrop15_ph_clean | 0.567045 | 0.475103 | 0.703036 | 0.477147 | 0.696340 | 0.057819 | 0.055691 |
| ph_clean | S7_M03 | 0.618444 | 0.513106 | 0.752632 | 0.514659 | 0.741838 | 0.059387 | 0.057459 |
| oc_pct_clean | S7_M05 | 0.294027 | 0.187965 | 0.543173 | 0.186987 | 0.535581 | 0.093628 | 0.092312 |
| oc_pct_clean | S6_D01_oc_pct_clean | 0.298750 | 0.195427 | 0.532138 | 0.196664 | 0.526371 | 0.087616 | 0.086463 |
| oc_pct_clean | S7_M03 | 0.302750 | 0.203386 | 0.509939 | 0.203642 | 0.509334 | 0.080507 | 0.079930 |
| oc_pct_clean | S1_ridge_oc_pct_clean | 0.324984 | 0.212927 | 0.578780 | 0.212188 | 0.569729 | 0.094541 | 0.093539 |
| oc_pct_clean | S5_A10_random_forest_oc_pct_clean | 0.330880 | 0.217005 | 0.601475 | 0.214400 | 0.593893 | 0.098981 | 0.098045 |

## 3. Undefined Replicates & Structural Limitations
- Zero undefined bootstrap replicates occurred across Cohort A, Cohort C, Cohort B, and outside-top-3 analyses.
- **Cluster Leverage:** With `49.68%` of sites concentrated in `3` blocks, percentile bootstrap intervals assume exchangeable `50 km` clusters; heavy cluster-size imbalance limits asymptotic precision for detecting small (`< 0.02`) MAE differences.
- **Residual Spatial Autocorrelation:** Positive residual Moran's I persists after model fitting, indicating unmodeled regional soil-parent-material / management / laboratory effects.
- **Point-to-Polygon Gap & Production Gate Status:** Models were trained on point-buffer covariates, not polygon zonal averages; production deployment remains blocked (`0` deployed research models).