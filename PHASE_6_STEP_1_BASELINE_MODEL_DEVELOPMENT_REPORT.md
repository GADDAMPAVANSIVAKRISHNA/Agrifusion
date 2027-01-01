# AgriFusion Phase 6 Step 1 — Statistical and Linear Baseline Model Development

**Completion date:** 2026-12-11  
**Status:** Complete; no independent test set was used.

## Executive summary

Phase 6 Step 1 trained mean, median, linear and Ridge alpha=1.0 baselines for soil pH and standardized soil organic carbon. All eight fitted Joblib artifacts were reload-tested with zero prediction difference.

Preliminary validation:

| Target | Strongest validation MAE | MAE | RMSE | R2 | Mean bias |
|---|---|---:|---:|---:|---:|
| pH | Ridge | 0.581682 pH | 0.756291 pH | 0.300017 | -0.154434 pH |
| Organic carbon | Median for MAE; Ridge for RMSE/R2 | 0.271018 / 0.274135 % OC | 0.438819 / 0.409557 % OC | -0.019247 / 0.112156 | -0.060301 / 0.011921 % OC |

For OC, median has the lowest validation MAE, while Ridge has the lowest validation RMSE and highest R2. These are not final model claims.

No test predictions or test metrics were generated.

## Environment

- Python: 3.11.9.
- NumPy: 2.4.6.
- Pandas: 3.1.2.
- PyArrow: 26.0.1.
- SciPy: 1.17.1.
- Scikit-learn: 1.9.1.
- Joblib: 1.6.0.
- Matplotlib: 3.11.2.
- CPU: 16 logical / 8 physical.
- RAM: 13.86 GB.
- GPU: unavailable.

The production API container was not modified.

## Data and split protection

- Training pH/OC: 7,000 rows.
- Validation pH/OC: 1,500 rows.
- Independent test: 1,500 rows, not loaded by model code.
- Predictor count: 126.
- Spatial CV: five folds inside training partition.
- Seed: 42.
- The test set has no prediction or metric artifact.

## Preprocessing

The actual pipelines use:

- Median imputation with missingness indicators for numeric predictors.
- Standardization for linear and Ridge numeric predictors.
- One-hot encoding for `ter_landform_class`.
- Unknown categorical handling.
- Training/fold-only fitted statistics.

The final transformed feature count was 208 for all eight target/algorithm pipelines.

## Training results

### Soil pH

| Algorithm | Validation MAE | Validation RMSE | Validation R2 | Bias |
|---|---:|---:|---:|---:|
| Mean | 0.804820 | 0.971443 | -0.154900 | -0.355772 |
| Median | 0.705625 | 0.907206 | -0.007212 | -0.076767 |
| Linear | 0.582962 | 0.757593 | 0.297605 | -0.152616 |
| Ridge alpha=1 | 0.581682 | 0.756291 | 0.300017 | -0.154434 |

Out-of-fold spatial-CV performance:

| Algorithm | CV MAE mean | CV RMSE mean | CV R2 mean |
|---|---:|---:|---:|
| Mean | 0.888904 | 1.087591 | -0.006485 |
| Median | 0.865077 | 1.118211 | -0.063338 |
| Linear | 0.625813 | 0.803279 | 0.450443 |
| Ridge | 0.623870 | 0.800957 | 0.453643 |

### Soil organic carbon

| Algorithm | Validation MAE | Validation RMSE | Validation R2 | Bias |
|---|---:|---:|---:|---:|
| Mean | 0.307966 | 0.439307 | -0.021516 | 0.063756 |
| Median | 0.271018 | 0.438819 | -0.019247 | -0.060301 |
| Linear | 0.275208 | 0.409792 | 0.111135 | 0.012062 |
| Ridge | 0.274135 | 0.409557 | 0.112156 | 0.011921 |

Out-of-fold spatial-CV performance:

| Algorithm | CV MAE mean | CV RMSE mean | CV R2 mean |
|---|---:|---:|---:|
| Mean | 0.317248 | 0.549053 | -0.003760 |
| Median | 0.299782 | 0.561454 | -0.047996 |
| Linear | 0.297107 | 0.523661 | 0.091030 |
| Ridge | 0.295738 | 0.522295 | 0.095918 |

## Stability and residual findings

The 208-column transformed training matrices are rank deficient: rank 130 of 208. Ordinary Linear Regression coefficients are unstable:

- pH maximum absolute coefficient: 231.602.
- OC maximum absolute coefficient: 100.515.

Ridge reduces them substantially:

- pH maximum absolute coefficient: 1.150.
- OC maximum absolute coefficient: 0.358.

Linear coefficients are not causal effects. Ridge is the preferred preliminary linear regularization baseline.

## Residual and regional analysis

Actual-versus-predicted, residual histogram and residual-versus-predicted charts were generated for every target/algorithm. Regional and complete/partial modality summaries are in `AGRIFUSION_BASELINE_RESIDUAL_ANALYSIS.json`.

A descriptive nearest-neighbour residual correlation was calculated:

- pH Linear 0.460; Ridge 0.462.
- OC Linear 0.496; Ridge 0.497.

This is not a Moran-I statistic and does not prove spatial independence.

## Artifacts

Eight Joblib models, 16 validation/OOF Parquet prediction files, 24 PNG/SVG charts, and experiment/metrics manifests were written to:

`services/api/model_development/phase6_step1_output/`

All reloaded trusted local models reproduced validation predictions with 0.0 maximum absolute reload error.

## Testing and application integrity

- Host baseline tests: 4/4 passed.
- Container backend suite: 72 tests ran; 67 passed and 5 skipped for host-only package/manifest tests.
- Host baseline suite: 4/4 passed.
- Frontend lint and TypeScript were verified in the previous Phase 5 state and remain unchanged.
- Docker services remain healthy.
- Field 43 and Field 11 database records remain intact.
- Database, volumes and original Phase 5 datasets were not modified.

## Test-set protection

No test partition target values were used for fitting or model selection. No test predictions or test metrics were generated. The independent test remains locked.

## Recommendation for Phase 6 Step 2

Proceed to Random Forest using the same pH and OC datasets, spatial CV folds, 126-predictor allowlist and training-fold-only preprocessing. Preserve Ridge and median baselines as comparators. Do not inspect or tune against the independent test set.
