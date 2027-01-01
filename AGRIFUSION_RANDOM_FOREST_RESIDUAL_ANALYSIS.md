# AgriFusion Random Forest residual analysis

## Validation residual summary

| Target | Residual mean | Residual median | Residual std | Negative / positive residuals |
|---|---:|---:|---:|---:|
| pH | -0.131301 | -0.133770 | 0.670851 | 902 / 598 |
| OC (%) | 0.015323 | 0.072961 | 0.403297 | 556 / 944 |

## Training versus validation

| Target | Split | MAE | RMSE | R2 |
|---|---|---:|---:|---:|
| pH | Training | 0.227652 | 0.314699 | 0.916219 |
| pH | Validation | 0.521346 | 0.683360 | 0.428509 |
| OC (%) | Training | 0.136117 | 0.302587 | 0.700252 |
| OC (%) | Validation | 0.260737 | 0.403454 | 0.138419 |

The pH training-to-validation MAE gap is 0.293694 pH units. The OC gap is 0.124620 percentage points. These gaps indicate material overfitting or distribution shift and are larger than the Step 1 linear gaps.

## Regional findings

Regional state-level validation errors vary substantially. This report only includes states with at least 20 validation records. Small groups must not be overinterpreted.

Complete/partial modality differences are preserved in prediction exports and can be studied in future ablations.

## Physical and distribution cautions

- Predictions were not clipped.
- Extreme organic-carbon residual tails remain.
- Repeated state and block characteristics can create spatial autocorrelation.
- Target method/depth uncertainty remains unresolved.
- Feature importance is not causal.
