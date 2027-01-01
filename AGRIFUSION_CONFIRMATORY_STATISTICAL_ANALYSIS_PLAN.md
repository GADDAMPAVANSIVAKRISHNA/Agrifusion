# AgriFusion Confirmatory Statistical Analysis Plan

- **Design:** Paired spatial cluster evaluation across **`59` disjoint `50 km` `EPSG:7755` spatial blocks** (`n=948` unique locations >= `10.0 km` from nearest Phase 5–6 sample and `0` shared `0.1°` ERA5-Land cells).
- **Primary Error Metric:** Mean Absolute Error (**MAE**).
- **Co-Reported Calibration & Spread Metrics:** RMSE, R² (coefficient of determination using confirmatory ground-truth variance), MSE, Mean Signed Bias (`mean(pred - true)`), Median AE, `90th`/`95th` percentile `|error|`, `pred_std / true_std`, and residual Spatial Moran's I.
- **Inference & Multiple-Comparison Control:** `1,000`-replicate paired **50 km block cluster bootstrap** (`seed=42`, sampling whole `spatial_block_50km_id` clusters with replacement) with **Holm-Bonferroni** family-wise error adjustment per target.

## Pre-Specified Hypothesis Tests

### Primary Confirmatory Comparisons
1. **`ph_clean`: `S4_opt_xgboost_ph_clean` vs `S7_M03` (`ph` head):** Tests whether `S4_opt_xgboost`'s development validation edge (`0.51865` vs `0.53467`) or `S7_M03`'s retrospective test advantage (`0.47031` vs `0.48011`) replicates on genuinely unseen spatial blocks.
2. **`ph_clean`: `S4_opt_xgboost_ph_clean` vs `S6_D01_ph_clean`:** Quantifies actual out-of-sample benefit of `126` full multimodal predictors vs ultra-lightweight `44` Wx+Ter static MLP.
3. **`oc_pct_clean`: `S6_D01_oc_pct_clean` vs `S7_M03` (`oc` head):** Tests single-target Wx+Ter MLP vs joint multitask Temporal CNN generalization.
4. **`oc_pct_clean`: `S6_D01_oc_pct_clean` vs `S5_A10_random_forest_oc_pct_clean`:** Directly tests Huber downward bias (`-0.04145`) vs unbiased Random Forest calibration (`+0.00301`) on unseen regions.

### Secondary & Missing-Data Handling Rules
- Secondary comparisons: `S1_ridge_oc_pct_clean vs S6_D01_oc_pct_clean`, `S7_M05 vs S7_M03`, `S6_D05_moddrop15_ph_clean vs S4_opt_xgboost_ph_clean`.
- **Missing-Modality Policy:** Report BOTH **All-Eligible Pooled (`n=948`)** (using each frozen model's exact training imputation / modality gating rule, highlighting `M05`/`D05_moddrop15` on partial records) AND the **Complete-Multimodal Subset** cleanly without post-hoc sample dropping.
