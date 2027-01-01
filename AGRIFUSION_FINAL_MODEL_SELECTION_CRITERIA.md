# AgriFusion Final Model Selection Criteria & Decision Framework

- **Version:** `6.8.0`
- **Selection Cutoff:** Strictly **Development Partitions Only** (`train` 5-fold Spatial CV `n=7,000` + `validation` `n=1,500`).
- **Retrospective Test Usage:** `used_for_step8_selection = false`. Held-out test metrics observed in `model_evaluation/results/` were NOT used to tune hyperparameters, re-rank winners, calibrate biases, or revise loss weights.

## 1. Six Quantitative & Scientific Selection Criteria

| Criterion | Primary Metric(s) | Threshold / Decision Rule | Why It Matters Scientifically |
| :--- | :--- | :--- | :--- |
| **1. Spatial Validation Error** | `dev_val_mae` & `dev_val_rmse` (`n=1,500`, `233` unseen `50 km` blocks) | Minimize MAE while avoiding RMSE inflation (`dev_val_rmse` penalty if MAE gains come solely from tail compression) | Point-level MAE rewards median accuracy; RMSE & R² expose severe shrinkage on alkaline/acidic pH and high-OC soils. |
| **2. Spatial Cross-Validation Stability** | `dev_cv_mae ± dev_cv_mae_std`, `dev_cv_r2` (`5 folds`, `7,000` samples) | Require narrow fold variance and consistent rank relative to single validation split | Prevents picking a seed/hyperparameter artifact overfitted to the `233` validation blocks. |
| **3. Calibration & Mean Bias** | `dev_val_bias = mean(pred - true)` | Penalize systematic bias exceeding `|bias| > 0.05` pp (OC) or `> 0.15` pH | Prevents Huber/L1 loss from systematically underpredicting fertile organic carbon soils (`M02`: `-0.06500` pp; `M04`: `-0.21160` pH). |
| **4. Spatial Statistical Significance & Moran's I** | Paired `50 km` block-bootstrap 95% CI (Holm-Bonferroni adjusted) + Residual Moran's I | Prefer simpler / lower-Moran models when complex deep models fail significance after spatial cluster correction | Ensures added architectural complexity delivers real generalization rather than spatial overfitting (`233` clusters). |
| **5. Outage & Modality Resilience** | `mask_all_satellites`, `mask_landsat`, `mask_weather` % MAE degradation | Explicitly assign separate fallback slots (`M05`, `D05_moddrop15`) trained with `p=0.15` modality dropout | Real Indian agricultural monitoring faces monsoon optical cloud gaps and sensor dropouts. |
| **6. Deployment & Inference Feasibility** | Parameter count, `artifact_bytes`, `inference_ms_per_sample`, Training-to-Inference compatibility class | Require explicit blocker classification before any live OpenFarm integration | Distinguishes models needing only tabular archive weather/terrain alignment from those blocked on unsmoothed GEE `sigma0` & sequence stores. |

## 2. Candidate Acceptance vs Rejection Audit

| Candidate Evaluated | Target | Dev Val MAE | Dev Val RMSE | Dev Val R² | Dev Val Bias | Step 8 Disposition & Exact Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`S4_opt_xgboost_ph_clean`** | `ph_clean` | **0.51865** | **0.67840** | **0.43678** | -0.09797 | **SELECTED — Recommended Soil pH Model.** Top development MAE, RMSE, R², lowest Moran's I (`0.1833`), `0.015 ms/sample`. |
| **`S5_A12_xgboost_ph_clean`** | `ph_clean` | 0.51932 | 0.67917 | 0.43550 | -0.09800 | **SAR-Free Companion.** Within `+0.00067` pH of full A11 without needing Sentinel-1 `sigma0`. |
| **`S5_A10_random_forest_ph_clean`** | `ph_clean` | 0.52032 | 0.68160 | 0.43140 | -0.09600 | **Weather+Terrain Reference.** Uses `44` predictors (`0` satellites); shows weather+terrain drives >98% of tree pH skill. |
| **`S6_D01_ph_clean`** | `ph_clean` | 0.54552 | 0.72256 | 0.36106 | -0.03329 | **SELECTED — Ultra-Lightweight Static Baseline** (`5,441` params, `37 KB`, `44` static cols). |
| **`S6_D01_oc_pct_clean`** | `oc_pct_clean` | **0.24355** | 0.39137 | 0.18926 | -0.04145 | **SELECTED — Recommended Research DL OC Model.** Beats `M02` on RMSE, R², bias stability, and parameter parsimony (`5,441` params). |
| **`S7_M02` (OC Head)** | `oc_pct_clean` | **0.24024** | 0.39381 | 0.17911 | **-0.06500** | **REJECTED as Primary Winner.** Huber shrinkage inflated negative bias (`-0.06500`), lowered R², and hurt pH (`-2.96%`). |
| **`S7_M01` (OC Head)** | `oc_pct_clean` | 0.24533 | **0.38896** | **0.19923** | -0.02534 | **Highest OC Dev Variance Explained.** Strong shared-MLP R² companion (`14,242` params), slightly weaker on pH (`-0.07%` transfer). |
| **`S5_A10_random_forest_oc_pct_clean`** | `oc_pct_clean` | 0.25606 | 0.39538 | 0.17254 | **+0.00301** | **SELECTED — Unbiased Tree OC Companion.** Avoids deep-network downward median shift; unbiased mean calibration. |
| **`S7_M03` (Dual Head)** | `ph_clean, oc_pct_clean` | pH `0.53467` / OC `0.24449` | pH `0.70134` / OC `0.39217` | pH `0.3980` / OC `0.1859` | pH `-0.0327` / OC `-0.0486` | **SELECTED — Recommended Unified Multitask Model.** Only Step 7 architecture with positive transfer on BOTH outputs (`+1.15%` pH, `+0.08%` OC). |
| **`S7_M03_cap` (Dual Head)** | `ph_clean, oc_pct_clean` | pH `0.53032` / OC `0.24720` | pH `0.69983` / OC `0.40129` | pH `0.4006` / OC `0.1476` | pH `+0.0013` / OC `-0.0336` | **Param-Matched Control.** Strongest multitask pH (`+1.96%`), but negative OC transfer (`-1.03%`) and higher OC RMSE (`0.40129`). |
| **`S7_M04` (Dual Head)** | `ph_clean, oc_pct_clean` | pH `0.56561` / OC `0.24859` | pH `0.73711` / OC `0.39642` | pH `0.3351` / OC `0.1682` | pH **-0.21160** / OC `-0.0277` | **REJECTED (Negative Result).** Cross-task attention degraded pH (`-4.56%`, Holm `p=0.02997` vs `M03`). |
| **`S7_M05` & `S6_D05_moddrop15`** | Fallbacks | pH `0.54803` / `0.54052` | pH `0.72379` / `0.70641` | pH `0.3589` / `0.3893` | pH `-0.0680` / N/A | **SELECTED — Missing-Modality Fallbacks.** Best robustness under complete satellite outages (`+1.58%` / `+5.46%` pH loss). |
