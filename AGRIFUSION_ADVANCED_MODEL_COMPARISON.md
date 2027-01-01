# AgriFusion Phase 6 Step 6 — Advanced Model Benchmark Comparison

All validation metrics evaluated on identical `1,500`-row external validation set (`1,446` complete + `54` partial). Independent test set (`1,500`) remains strictly locked.

## `ph_clean` (pH units)

| Model / Experiment | Family | Params | Val MAE | Val RMSE | Val R² | Val Bias | CV Mean MAE | CV Fold Std | Complete Val MAE | Partial Val MAE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean Baseline | Step 1/4 Ref | - | 0.80482 | 0.97144 | -0.1549 | -0.3558 | - | - | - | - |
| Median Baseline | Step 1/4 Ref | - | 0.70562 | 0.90721 | -0.0072 | -0.0768 | - | - | - | - |
| Linear Regression | Step 1/4 Ref | - | 0.58296 | 0.75759 | 0.2976 | -0.1526 | - | - | - | - |
| Ridge Regression | Step 1/4 Ref | - | 0.58168 | 0.75629 | 0.3000 | -0.1544 | - | - | - | - |
| Optimized RF (A11, 126) | Step 1/4 Ref | - | 0.52135 | 0.68336 | 0.4285 | -0.1313 | - | - | - | - |
| Optimized XGBoost (A11, 126) | Step 1/4 Ref | - | 0.51865 | 0.67840 | 0.4368 | -0.0980 | - | - | - | - |
| RF A10 (Weather+Terrain) | Step 5 RF | - | 0.52032 | 0.68160 | 0.4314 | -0.1177 | 0.55058 | 0.0309 | 0.51261 | 0.72687 |
| RF A04 (Weather Only) | Step 5 RF | - | 0.53241 | 0.69341 | 0.4116 | -0.1176 | 0.53457 | 0.0284 | 0.52268 | 0.79316 |
| **D05** (Temporal CNN plus static weather and terrain) | temporal_cnn | 49,988 | 0.54091 | 0.71920 | 0.3670 | 0.0325 | 0.57577 | 0.0193 | 0.53432 | 0.71747 |
| **D01** (Static weather plus terrain MLP) | static_mlp | 5,441 | 0.54552 | 0.72256 | 0.3611 | -0.0333 | 0.57034 | 0.0288 | 0.53795 | 0.74828 |
| **D06** (Temporal Transformer plus static weather and terrain) | temporal_transformer | 56,612 | 0.55158 | 0.72711 | 0.3530 | -0.0727 | 0.57942 | 0.0258 | 0.54587 | 0.70447 |
| **D02** (Full approved tabular feature MLP) | static_mlp | 15,681 | 0.55779 | 0.73331 | 0.3419 | -0.0919 | 0.59443 | 0.0235 | 0.55331 | 0.67785 |
| **D07** (Hybrid Temporal CNN-Transformer plus static weather and terrain) | hybrid_cnn_transformer | 66,116 | 0.55835 | 0.73682 | 0.3356 | -0.1292 | 0.57833 | 0.0312 | 0.55195 | 0.72984 |
| **D08** (Hybrid Temporal CNN-Transformer plus approved full static covariates) | hybrid_cnn_transformer | 76,356 | 0.55910 | 0.74436 | 0.3219 | -0.0233 | 0.60337 | 0.0245 | 0.55433 | 0.68677 |
| **D04** (Satellite sequence-only Temporal Transformer) | temporal_transformer | 49,156 | 0.60530 | 0.79902 | 0.2187 | -0.0811 | 0.71252 | 0.0156 | 0.59707 | 0.82570 |
| **D03** (Satellite sequence-only 1D Temporal CNN) | temporal_cnn | 42,532 | 0.62402 | 0.81412 | 0.1889 | -0.1635 | 0.70708 | 0.0149 | 0.61079 | 0.97806 |

## `oc_pct_clean` (percentage points)

| Model / Experiment | Family | Params | Val MAE | Val RMSE | Val R² | Val Bias | CV Mean MAE | CV Fold Std | Complete Val MAE | Partial Val MAE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean Baseline | Step 1/4 Ref | - | 0.30797 | 0.43931 | -0.0215 | 0.0638 | - | - | - | - |
| Median Baseline | Step 1/4 Ref | - | 0.27102 | 0.43882 | -0.0192 | -0.0603 | - | - | - | - |
| Linear Regression | Step 1/4 Ref | - | 0.27521 | 0.40979 | 0.1111 | 0.0121 | - | - | - | - |
| Ridge Regression | Step 1/4 Ref | - | 0.27413 | 0.40956 | 0.1122 | 0.0119 | - | - | - | - |
| Optimized RF (A11, 126) | Step 1/4 Ref | - | 0.25978 | 0.39716 | 0.1651 | 0.0073 | - | - | - | - |
| Optimized XGBoost (A11, 126) | Step 1/4 Ref | - | 0.25764 | 0.39890 | 0.1578 | -0.0030 | - | - | - | - |
| RF A10 (Weather+Terrain) | Step 5 RF | - | 0.25606 | 0.39538 | 0.1725 | 0.0030 | 0.27704 | 0.0188 | 0.25782 | 0.20885 |
| RF A04 (Weather Only) | Step 5 RF | - | 0.25738 | 0.40003 | 0.1530 | 0.0030 | 0.27801 | 0.0171 | 0.25917 | 0.20954 |
| **D01** (Static weather plus terrain MLP) | static_mlp | 5,441 | 0.24355 | 0.39137 | 0.1893 | -0.0414 | 0.27512 | 0.0198 | 0.24497 | 0.20560 |
| **D05** (Temporal CNN plus static weather and terrain) | temporal_cnn | 49,988 | 0.24468 | 0.39289 | 0.1829 | -0.0518 | 0.27742 | 0.0229 | 0.24595 | 0.21082 |
| **D08** (Hybrid Temporal CNN-Transformer plus approved full static covariates) | hybrid_cnn_transformer | 76,356 | 0.24565 | 0.40304 | 0.1402 | -0.0639 | 0.28095 | 0.0201 | 0.24711 | 0.20668 |
| **D06** (Temporal Transformer plus static weather and terrain) | temporal_transformer | 56,612 | 0.24700 | 0.39077 | 0.1917 | -0.0219 | 0.27617 | 0.0228 | 0.24877 | 0.19976 |
| **D07** (Hybrid Temporal CNN-Transformer plus static weather and terrain) | hybrid_cnn_transformer | 66,116 | 0.25661 | 0.39834 | 0.1601 | -0.0090 | 0.27525 | 0.0195 | 0.25915 | 0.18844 |
| **D02** (Full approved tabular feature MLP) | static_mlp | 15,681 | 0.25719 | 0.39745 | 0.1639 | -0.0199 | 0.27800 | 0.0152 | 0.25796 | 0.23649 |
| **D03** (Satellite sequence-only 1D Temporal CNN) | temporal_cnn | 42,532 | 0.26802 | 0.41922 | 0.0698 | -0.0203 | 0.28613 | 0.0199 | 0.26859 | 0.25268 |
| **D04** (Satellite sequence-only Temporal Transformer) | temporal_transformer | 49,156 | 0.27167 | 0.42738 | 0.0332 | -0.0186 | 0.28920 | 0.0209 | 0.27313 | 0.23253 |
