# AgriFusion Phase 6 Step 7 — Multitask Learning & Cross-Task Attention Report

- **Generated (UTC):** 2026-12-17T16:28:47.451035+00:00
- **Scope:** Joint prediction of soil pH (`ph_clean`, pH units) and organic carbon (`oc_pct_clean`, percentage points) across `6` controlled configurations (`M01`–`M05` + parameter-matched non-attention control `M03_cap`), trained on `train=7,000` (5 spatial 50 km CV folds with disjoint inner stopping) and evaluated on `validation=1,500`. `test=1,500` remains strictly locked inside Phase 6 Step 7 (`0` test predictions in `phase6_step7_output/`).
- **Joint Population:** `7,000 / 7,000` train and `1,500 / 1,500` validation carry both non-null `ph_clean` and `oc_pct_clean` (`corr(ph, oc) = -0.26275` on train); explicit availability masks retained.

## 1. Execution Inventory & Compute Summary
- **Completed Joint Models:** `6/6` configurations (`30` primary spatial CV fits + `6` full dev fits + `24` extra-seed fits + `10` CV Huber/MSE bias-diagnostic fits = **`70` total joint PyTorch fits**).
- **Main Matrix Compute Runtime:** `5051.92s` (`84.20 min`, CPU `PyTorch 2.15.0+cpu`, `threads=4`). Peak RSS: `692.20 MB`. Reload max diff: `0.00e+00`.

## 2. Joint Multitask Results (`M01`–`M05` + `M03_cap`) & Best Multitask Model
- **Best Balanced Joint Multitask Model:** **`M03`**
- **Best Multitask on Soil pH (`ph_clean`):** **`M03_cap`** (`Val MAE = 0.53032`, `RMSE = 0.69983`, `R² = 0.4006`; vs Step 6 `D05` `0.54091`, Step 4 `XGB A11` `0.51865`).
- **Best Multitask on Organic Carbon (`oc_pct_clean`):** **`M02`** (`Val MAE = 0.24024`, `RMSE = 0.39381`, `R² = 0.1791`, `Bias = -0.06500`; vs Step 6 `D01` `0.24355` / `D05` `0.24468`, Step 5 `RF A10` `0.25606`).

| experiment_id | target | param_count | val_mae | val_rmse | val_r2 | val_mean_bias | cv_mean_mae | cv_fold_mae_std | transfer_pct_vs_single | cv_median_best_epoch | cv_seconds | train_seconds |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M01 | oc_pct_clean | 14242 | 0.24533 | 0.38896 | 0.19923 | -0.02534 | 0.27169 | 0.02351 | -0.73191 | 33 | 104.11636 | 28.04350 |
| M02 | oc_pct_clean | 48546 | 0.24024 | 0.39381 | 0.17911 | -0.06500 | 0.26852 | 0.01992 | 1.35784 | 33 | 256.53930 | 63.68774 |
| M03 | oc_pct_clean | 54405 | 0.24449 | 0.39217 | 0.18592 | -0.04862 | 0.27648 | 0.02253 | 0.07770 | 15 | 403.11692 | 84.32172 |
| M03_cap | oc_pct_clean | 88857 | 0.24720 | 0.40129 | 0.14762 | -0.03357 | 0.27106 | 0.01899 | -1.02844 | 14 | 352.92011 | 63.06281 |
| M04 | oc_pct_clean | 88709 | 0.24859 | 0.39642 | 0.16818 | -0.02773 | 0.27589 | 0.01861 | -1.59763 | 16 | 503.72610 | 102.22954 |
| M05 | oc_pct_clean | 88709 | 0.24836 | 0.39573 | 0.17108 | -0.03622 | 0.27469 | 0.01866 | -1.50443 | 15 | 3008.50865 | 81.65118 |
| M01 | ph_clean | 14242 | 0.54591 | 0.72527 | 0.35626 | -0.10459 | 0.57055 | 0.03699 | -0.07196 | 33 | 104.11636 | 28.04350 |
| M02 | ph_clean | 48546 | 0.56168 | 0.75232 | 0.30736 | -0.03518 | 0.56396 | 0.04293 | -2.96160 | 33 | 256.53930 | 63.68774 |
| M03 | ph_clean | 54405 | 0.53467 | 0.70134 | 0.39804 | -0.03274 | 0.57952 | 0.02946 | 1.15392 | 15 | 403.11692 | 84.32172 |
| M03_cap | ph_clean | 88857 | 0.53032 | 0.69983 | 0.40063 | 0.00129 | 0.58410 | 0.02293 | 1.95852 | 14 | 352.92011 | 63.06281 |
| M04 | ph_clean | 88709 | 0.56561 | 0.73711 | 0.33507 | -0.21160 | 0.58501 | 0.02288 | -4.56477 | 16 | 503.72610 | 102.22954 |
| M05 | ph_clean | 88709 | 0.54803 | 0.72379 | 0.35889 | -0.06805 | 0.57611 | 0.03329 | -1.31643 | 15 | 3008.50865 | 81.65118 |

## 3. Positive / Negative Transfer, Attention Ablation & Bias Investigation
| experiment_id | matched_single_target | ph_single_mae | ph_mt_mae | ph_transfer_pct | oc_single_mae | oc_mt_mae | oc_transfer_pct | transfer_classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M01 | D01 | 0.54552 | 0.54591 | -0.07196 | 0.24355 | 0.24533 | -0.73191 | Negative transfer on BOTH tasks |
| M02 | D01 | 0.54552 | 0.56168 | -2.96160 | 0.24355 | 0.24024 | 1.35784 | Mixed: OC improves, pH deteriorates |
| M03 | D05 | 0.54091 | 0.53467 | 1.15392 | 0.24468 | 0.24449 | 0.07770 | Positive transfer on BOTH tasks |
| M03_cap | D05 | 0.54091 | 0.53032 | 1.95852 | 0.24468 | 0.24720 | -1.02844 | Mixed: pH improves, OC deteriorates |
| M04 | D05 | 0.54091 | 0.56561 | -4.56477 | 0.24468 | 0.24859 | -1.59763 | Negative transfer on BOTH tasks |
| M05 | D05_moddrop15 | 0.54091 | 0.54803 | -1.31643 | 0.24468 | 0.24836 | -1.50443 | Negative transfer on BOTH tasks |

- **Cross-Task Attention (`M04` vs `M03` & Capacity-Control `M03_cap`):** pH `M04 (0.56561) - M03 (0.53467) = +0.03093` (`95% CI [+0.01272, +0.04850]`, Holm `p = 0.0300`); vs capacity control `M03_cap (0.53032) = +0.03529` (`p = 0.0300`). OC `M04 (0.24859) - M03 (0.24449) = +0.00410` (`95% CI [-0.00082, +0.00930]`, Holm `p = 1.0000`); vs `M03_cap = +0.00139` (`p = 1.0000`).
- **Modality Dropout (`M05` vs `M04`):** `M05` (`p=0.15`) vs `M04` pH `delta_MAE = -0.01757` (`M05=0.54803` vs `M04=0.56561`, Holm `p = 0.4675`), OC `delta_MAE = -0.00023` (`M05=0.24836` vs `M04=0.24859`, Holm `p = 1.0000`).
- **M02 Lower Organic Carbon MAE vs Bias & Generalization (`M02` vs `M01` & `D01`):** `M02` achieves lower OC Val MAE (`0.24024`) than `M01` (`0.24533`) and `D01` (`0.24355`), **at the cost of substantially stronger negative bias (`M02 bias=-0.06500` vs `M01=-0.02534` vs `D01=-0.04145`), worse OC RMSE (`M02=0.39381` vs `M01=0.38896` vs `D01=0.39137`), lower OC R² (`M02=0.1791` vs `M01=0.1992` vs `D01=0.1893`), and pH deterioration (`M02 pH Val MAE=0.56168` vs `M01=0.54591`)** — confirming MAE compression via downward Huber shift rather than uniform generalization gain.
- **Negative OC Bias & Loss Diagnostic:** Huber-trained models show negative signed OC validation bias (`M02=-0.06500`, `M03=-0.04862`, `M04=-0.02773`) on right-skewed OC; in `M04` 5-fold CV-only diagnostic, `Huber` (`cv_bias=-0.04625`, `cv_mae=0.27589`) vs `MSE` (`cv_bias=-0.03941`, `cv_mae=0.27925`) quantifies median-seeking bias vs variance-minimizing loss.
- All detailed statistical CIs, missing-modality stress tables, Huber-vs-MSE negative OC bias diagnostics, attention weight entropy checks, and residual breakdowns are in the companion Step 7 reports below.

## 4. Supporting Step 7 Deliverables
- [AGRIFUSION_MULTITASK_ARCHITECTURE.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_ARCHITECTURE.md)
- [AGRIFUSION_CROSS_TASK_ATTENTION_ARCHITECTURE.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_CROSS_TASK_ATTENTION_ARCHITECTURE.md)
- [AGRIFUSION_MULTITASK_MODEL_COMPARISON.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_MODEL_COMPARISON.md)
- [AGRIFUSION_POSITIVE_NEGATIVE_TRANSFER_REPORT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_POSITIVE_NEGATIVE_TRANSFER_REPORT.md)
- [AGRIFUSION_CROSS_TASK_ATTENTION_ABLATION_REPORT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_CROSS_TASK_ATTENTION_ABLATION_REPORT.md)
- [AGRIFUSION_MULTITASK_STATISTICAL_COMPARISON.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_STATISTICAL_COMPARISON.md)
- [AGRIFUSION_MULTITASK_ROBUSTNESS_REPORT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_ROBUSTNESS_REPORT.md)
- [AGRIFUSION_MULTITASK_RESIDUAL_ANALYSIS.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_RESIDUAL_ANALYSIS.md)
- [AGRIFUSION_MULTITASK_RESOURCE_REPORT.md](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_MULTITASK_RESOURCE_REPORT.md)
