# AgriFusion XGBoost residual analysis

## Validation residuals

| Target | Residual mean | Residual median | Residual std | Negative / positive |
|---|---:|---:|---:|---:|
| pH | -0.092297 | -0.091593 | 0.680293 | 842 / 658 |
| OC (%) | -0.001193 | 0.051409 | 0.407232 | 620 / 880 |

## Training versus validation

| Target | Training MAE | Validation MAE | MAE gap | Training R2 | Validation R2 |
|---|---:|---:|---:|---:|---:|
| pH | 0.242710 | 0.529664 | 0.286955 | 0.913653 | 0.423204 |
| OC (%) | 0.134758 | 0.264861 | 0.130103 | 0.874865 | 0.122199 |

The substantial training-validation gaps indicate overfitting or spatial distribution shift.

Predictions were not clipped. Regional, complete/partial modality and extreme-target residual differences remain separate from final test evaluation.
