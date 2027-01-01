# AgriFusion Phase 6 Step 7 — Multitask vs Single-Task & Tree Benchmark Comparison

All validation metrics evaluated on identical `1,500`-row external validation partition (`1,446` complete + `54` partial). Independent `1,500`-row test set strictly locked.

## `ph_clean` (pH units)

| Model / Experiment | Type | Params | Val MAE | Val RMSE | Val R² | Val Bias | CV Mean MAE | Complete MAE | Partial MAE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost A11** (Full 126) | Step 4/5 Tree | - | 0.51865 | 0.67840 | 0.4368 | -0.0980 | - | - | - |
| **RF A10** (Wx+Ter) | Step 5 Tree | - | 0.52032 | 0.68160 | 0.4314 | -0.1177 | 0.55058 | 0.51261 | 0.72687 |
| **D01** (Single-Target DL) | Step 6 ST | 5,441 | 0.54552 | 0.72256 | 0.3611 | -0.0333 | 0.57034 | 0.53795 | 0.74828 |
| **D05** (Single-Target DL) | Step 6 ST | 49,988 | 0.54091 | 0.71920 | 0.3670 | 0.0325 | 0.57577 | 0.53432 | 0.71747 |
| **D06** (Single-Target DL) | Step 6 ST | 56,612 | 0.55158 | 0.72711 | 0.3530 | -0.0727 | 0.57942 | 0.54587 | 0.70447 |
| **M03_cap** (D05 Temporal CNN Shared Multitask (Param-Matched Control)) | Step 7 MT | 88,857 | 0.53032 | 0.69983 | 0.4006 | 0.0013 | 0.58410 | 0.52360 | 0.71032 |
| **M03** (D05 Temporal CNN Shared Multitask) | Step 7 MT | 54,405 | 0.53467 | 0.70134 | 0.3980 | -0.0327 | 0.57952 | 0.52897 | 0.68745 |
| **M01** (Static Wx+Ter MLP Shared Multitask) | Step 7 MT | 14,242 | 0.54591 | 0.72527 | 0.3563 | -0.1046 | 0.57055 | 0.53714 | 0.78083 |
| **M05** (D05 Temporal CNN Multitask Cross-Task Attention + Modality Dropout (p=0.15)) | Step 7 MT | 88,709 | 0.54803 | 0.72379 | 0.3589 | -0.0680 | 0.57611 | 0.54181 | 0.71475 |
| **M02** (Static Wx+Ter MLP Multitask Cross-Task Attention) | Step 7 MT | 48,546 | 0.56168 | 0.75232 | 0.3074 | -0.0352 | 0.56396 | 0.55391 | 0.76959 |
| **M04** (D05 Temporal CNN Multitask Cross-Task Attention) | Step 7 MT | 88,709 | 0.56561 | 0.73711 | 0.3351 | -0.2116 | 0.58501 | 0.55869 | 0.75078 |

## `oc_pct_clean` (percentage points)

| Model / Experiment | Type | Params | Val MAE | Val RMSE | Val R² | Val Bias | CV Mean MAE | Complete MAE | Partial MAE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost A11** (Full 126) | Step 4/5 Tree | - | 0.25764 | 0.39890 | 0.1578 | -0.0030 | - | - | - |
| **RF A10** (Wx+Ter) | Step 5 Tree | - | 0.25606 | 0.39538 | 0.1725 | 0.0030 | 0.27704 | 0.25782 | 0.20885 |
| **D01** (Single-Target DL) | Step 6 ST | 5,441 | 0.24355 | 0.39137 | 0.1893 | -0.0414 | 0.27512 | 0.24497 | 0.20560 |
| **D05** (Single-Target DL) | Step 6 ST | 49,988 | 0.24468 | 0.39289 | 0.1829 | -0.0518 | 0.27742 | 0.24595 | 0.21082 |
| **D06** (Single-Target DL) | Step 6 ST | 56,612 | 0.24700 | 0.39077 | 0.1917 | -0.0219 | 0.27617 | 0.24877 | 0.19976 |
| **M02** (Static Wx+Ter MLP Multitask Cross-Task Attention) | Step 7 MT | 48,546 | 0.24024 | 0.39381 | 0.1791 | -0.0650 | 0.26852 | 0.24094 | 0.22156 |
| **M03** (D05 Temporal CNN Shared Multitask) | Step 7 MT | 54,405 | 0.24449 | 0.39217 | 0.1859 | -0.0486 | 0.27648 | 0.24569 | 0.21254 |
| **M01** (Static Wx+Ter MLP Shared Multitask) | Step 7 MT | 14,242 | 0.24533 | 0.38896 | 0.1992 | -0.0253 | 0.27169 | 0.24657 | 0.21213 |
| **M03_cap** (D05 Temporal CNN Shared Multitask (Param-Matched Control)) | Step 7 MT | 88,857 | 0.24720 | 0.40129 | 0.1476 | -0.0336 | 0.27106 | 0.24883 | 0.20344 |
| **M05** (D05 Temporal CNN Multitask Cross-Task Attention + Modality Dropout (p=0.15)) | Step 7 MT | 88,709 | 0.24836 | 0.39573 | 0.1711 | -0.0362 | 0.27469 | 0.24994 | 0.20626 |
| **M04** (D05 Temporal CNN Multitask Cross-Task Attention) | Step 7 MT | 88,709 | 0.24859 | 0.39642 | 0.1682 | -0.0277 | 0.27589 | 0.24989 | 0.21375 |
