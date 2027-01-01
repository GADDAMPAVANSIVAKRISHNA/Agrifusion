# AgriFusion Phase 6 Step 7 — Positive vs Negative Task Transfer Report

Formula: `Transfer (%) = ((single_task_MAE - multitask_MAE) / single_task_MAE) * 100` (positive = multitask improved; negative = multitask deteriorated).

| experiment_id | matched_single_target | ph_single_mae | ph_mt_mae | ph_transfer_pct | oc_single_mae | oc_mt_mae | oc_transfer_pct | transfer_classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M01 | D01 | 0.54552 | 0.54591 | -0.07196 | 0.24355 | 0.24533 | -0.73191 | Negative transfer on BOTH tasks |
| M02 | D01 | 0.54552 | 0.56168 | -2.96160 | 0.24355 | 0.24024 | 1.35784 | Mixed: OC improves, pH deteriorates |
| M03 | D05 | 0.54091 | 0.53467 | 1.15392 | 0.24468 | 0.24449 | 0.07770 | Positive transfer on BOTH tasks |
| M03_cap | D05 | 0.54091 | 0.53032 | 1.95852 | 0.24468 | 0.24720 | -1.02844 | Mixed: pH improves, OC deteriorates |
| M04 | D05 | 0.54091 | 0.56561 | -4.56477 | 0.24468 | 0.24859 | -1.59763 | Negative transfer on BOTH tasks |
| M05 | D05_moddrop15 | 0.54091 | 0.54803 | -1.31643 | 0.24468 | 0.24836 | -1.50443 | Negative transfer on BOTH tasks |

Each task is reported independently; averaged scores are never used to obscure negative transfer on either pH or organic carbon.
