# AgriFusion Phase 6 Step 1 baseline model comparison

## Soil pH

| Algorithm | Validation MAE | Validation RMSE | Validation R2 | Validation bias | CV MAE mean | CV RMSE mean | CV R2 mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | 0.804820 | 0.971443 | -0.154900 | -0.355772 | 0.888904 | 1.087591 | -0.006485 |
| Median | 0.705625 | 0.907206 | -0.007212 | -0.076767 | 0.865077 | 1.118211 | -0.063338 |
| Linear | 0.582962 | 0.757593 | 0.297605 | -0.152616 | 0.625813 | 0.803279 | 0.450443 |
| Ridge alpha=1 | 0.581682 | 0.756291 | 0.300017 | -0.154434 | 0.623870 | 0.800957 | 0.453643 |

Ridge is the strongest preliminary pH baseline on both validation MAE/RMSE/R2 and mean spatial-CV MAE/RMSE/R2.

## Organic carbon

Organic carbon values are reported in percent organic carbon.

| Algorithm | Validation MAE | Validation RMSE | Validation R2 | Validation bias | CV MAE mean | CV RMSE mean | CV R2 mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | 0.307966 | 0.439307 | -0.021516 | 0.063756 | 0.317248 | 0.549053 | -0.003760 |
| Median | 0.271018 | 0.438819 | -0.019247 | -0.060301 | 0.299782 | 0.561454 | -0.047996 |
| Linear | 0.275208 | 0.409792 | 0.111135 | 0.012062 | 0.297107 | 0.523661 | 0.091030 |
| Ridge alpha=1 | 0.274135 | 0.409557 | 0.112156 | 0.011921 | 0.295738 | 0.522295 | 0.095918 |

Median has the lowest validation MAE, while Ridge has the lowest validation RMSE and highest validation R2. Ridge is the strongest overall OC baseline across CV RMSE/R2 and nearly identical MAE.

## Scientific interpretation

These are exploratory baselines, not final models. pH and OC retain unknown reagent/combustion method, depth and coordinate-quality limitations. Linear coefficients are not causal effects.
