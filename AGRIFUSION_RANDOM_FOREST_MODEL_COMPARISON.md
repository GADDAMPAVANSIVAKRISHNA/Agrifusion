# AgriFusion Random Forest model comparison

## Soil pH

| Algorithm | Validation MAE | Validation RMSE | Validation R2 | Validation bias |
|---|---:|---:|---:|---:|
| Mean | 0.804820 | 0.971443 | -0.154900 | -0.355772 |
| Median | 0.705625 | 0.907206 | -0.007212 | -0.076767 |
| Linear | 0.582962 | 0.757593 | 0.297605 | -0.152616 |
| Ridge | 0.581682 | 0.756291 | 0.300017 | -0.154434 |
| Random Forest | 0.521346 | 0.683360 | 0.428509 | -0.131301 |

Compared with Ridge:

- MAE improvement: 10.37%.
- RMSE improvement: 9.64%.
- R2 absolute change: +0.128492.

Compared with Median:

- MAE improvement: 26.12%.

Pooled five-fold spatial-CV performance: MAE 0.561772, RMSE 0.733158, R2 0.543485. Ridge pooled CV: MAE 0.623870, RMSE 0.800957, R2 0.453643.

## Organic carbon

| Algorithm | Validation MAE | Validation RMSE | Validation R2 | Validation bias |
|---|---:|---:|---:|---:|
| Mean | 0.307966 | 0.439307 | -0.021516 | 0.063756 |
| Median | 0.271018 | 0.438819 | -0.019247 | -0.060301 |
| Linear | 0.275208 | 0.409792 | 0.111135 | 0.012062 |
| Ridge | 0.274135 | 0.409557 | 0.112156 | 0.011921 |
| Random Forest | 0.260737 | 0.403454 | 0.138419 | 0.015323 |

Compared with Median:

- MAE improvement: 3.80%.
- RMSE improvement: 8.06%.
- R2 absolute change: +0.157666.

Compared with Ridge:

- MAE improvement: 4.89%.
- RMSE improvement: 1.49%.
- R2 absolute change: +0.026263.

Pooled five-fold spatial-CV performance: MAE 0.281337, RMSE 0.511228, R2 0.136445. Ridge pooled CV: MAE 0.295738, RMSE 0.522295, R2 0.095918.

## Interpretation

Random Forest improves both targets on validation and pooled spatial-CV metrics. OC also improves on the median MAE baseline. These are preliminary validation results, not independent test performance.
