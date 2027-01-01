# AgriFusion XGBoost model comparison

## Soil pH

| Algorithm | Validation MAE | Validation RMSE | Validation R2 | Bias |
|---|---:|---:|---:|---:|
| Mean | 0.804820 | 0.971443 | -0.154900 | -0.355772 |
| Median | 0.705625 | 0.907206 | -0.007212 | -0.076767 |
| Linear | 0.582962 | 0.757593 | 0.297605 | -0.152616 |
| Ridge | 0.581682 | 0.756291 | 0.300017 | -0.154434 |
| Random Forest | 0.521346 | 0.683360 | 0.428509 | -0.131301 |
| XGBoost | 0.529664 | 0.686525 | 0.423204 | -0.092297 |

XGBoost versus Random Forest:

- MAE change: +0.008318 pH units (1.60% worse).
- RMSE change: +0.003165 pH units (0.46% worse).
- R2 change: -0.005306.

## Organic carbon

| Algorithm | Validation MAE | Validation RMSE | Validation R2 | Bias |
|---|---:|---:|---:|---:|
| Mean | 0.307966 | 0.439307 | -0.021516 | 0.063756 |
| Median | 0.271018 | 0.438819 | -0.019247 | -0.060301 |
| Linear | 0.275208 | 0.409792 | 0.111135 | 0.012062 |
| Ridge | 0.274135 | 0.409557 | 0.112156 | 0.011921 |
| Random Forest | 0.260737 | 0.403454 | 0.138419 | 0.015323 |
| XGBoost | 0.264861 | 0.407234 | 0.122199 | -0.001193 |

XGBoost versus Random Forest:

- MAE change: +0.004124 percentage points (1.58% worse).
- RMSE change: +0.003780 percentage points (0.94% worse).
- R2 change: -0.016220.

XGBoost also remains below the Random Forest OC median comparison threshold and above the OC median baseline's MAE by definition.

## Spatial cross-validation

pH pooled XGBoost: MAE 0.551392, RMSE 0.717262, R2 0.561879.

OC pooled XGBoost: MAE 0.286777, RMSE 0.513453, R2 0.127136.

The primary XGBoost validation and paired results do not support declaring it superior to Random Forest.
