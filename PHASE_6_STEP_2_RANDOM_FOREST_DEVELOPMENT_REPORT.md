# AgriFusion Phase 6 Step 2 — Random Forest Model Development

**Completion date:** 2026-12-11  
**Status:** Complete; independent test set remains locked.

## Executive summary

Two 300-tree Random Forest regression models were trained for soil pH and standardized soil organic carbon. Both used the existing 7,000-record training partition, five spatial CV folds and 126-predictor allowlist. The independent 1,500-record test set was not loaded into model training or evaluation code and generated no test predictions or metrics.

Measured validation results:

| Target | MAE | RMSE | R2 | Mean bias |
|---|---:|---:|---:|---:|
| pH | 0.521346 pH | 0.683360 pH | 0.428509 | -0.131301 pH |
| OC | 0.260737 percentage points | 0.403454 percentage points | 0.138419 | +0.015323 percentage points |

Random Forest improves both targets relative to the previous preliminary Ridge and median baselines.

## Hyperparameters

- 300 trees.
- Squared-error criterion.
- Maximum depth 20.
- Minimum split 5.
- Minimum leaf 3.
- Maximum features 0.7.
- Bootstrap enabled.
- Random seed 42.
- n_jobs -1.
- Transformed feature count 208.

## Spatial cross-validation

pH pooled out-of-fold:

- MAE 0.561772.
- RMSE 0.733158.
- R2 0.545274.
- Bias -0.001445.

OC pooled out-of-fold:

- MAE 0.281337.
- RMSE 0.511228.
- R2 0.136445.
- Bias 0.014847.

Fold details are in `AGRIFUSION_RANDOM_FOREST_CV_RESULTS.csv`.

## Comparison with Phase 6 Step 1

### Soil pH

| Algorithm | Validation MAE | Validation RMSE | Validation R2 |
|---|---:|---:|---:|
| Mean | 0.804820 | 0.971443 | -0.154900 |
| Median | 0.705625 | 0.907206 | -0.007212 |
| Linear | 0.582962 | 0.757593 | 0.297605 |
| Ridge | 0.581682 | 0.756291 | 0.300017 |
| Random Forest | 0.521346 | 0.683360 | 0.428509 |

Compared with Ridge:

- MAE improvement: 10.37%.
- RMSE improvement: 9.64%.
- R2 absolute change: +0.128492.

### Organic carbon

| Algorithm | Validation MAE | Validation RMSE | Validation R2 |
|---|---:|---:|---:|
| Mean | 0.307966 | 0.439307 | -0.021516 |
| Median | 0.271018 | 0.438819 | -0.019247 |
| Linear | 0.275208 | 0.409792 | 0.111135 |
| Ridge | 0.274135 | 0.409557 | 0.112156 |
| Random Forest | 0.260737 | 0.403454 | 0.138419 |

Random Forest beats the OC median baseline:

- MAE improvement: 3.80%.
- RMSE improvement: 8.06%.
- R2 absolute change versus median: +0.157666.

Compared with Ridge:

- MAE improvement: 4.89%.
- RMSE improvement: 1.49%.
- R2 absolute change: +0.026263.

## Overfitting assessment

Training diagnostics:

| Target | Training MAE | Training RMSE | Validation MAE | Validation RMSE |
|---|---:|---:|---:|---:|
| pH | 0.227652 | 0.314699 | 0.521346 | 0.683360 |
| OC | 0.136117 | 0.302587 | 0.260737 | 0.403454 |

The pH and OC validation errors remain substantially higher than training errors. This indicates a meaningful generalization gap and may include spatial distribution shift.

Average tree depth was 20 for both targets. Mean leaf counts were 1183.92 for pH and 874.61 for OC.

## Feature importance

pH top permutation features included relative humidity, 30-to-90-day temperature difference, 90-day precipitation, elevation and shallow soil moisture. OC top permutation features included terrain ruggedness, slope, elevation and deep/shallow soil moisture.

Impurity and permutation importance are exploratory and not causal. Correlated predictor groups can distort interpretation.

## Residual and regional findings

RF pH residual mean is -0.131301 pH and OC residual mean is +0.015323 percentage points. 902 pH residuals and 556 OC residuals are negative.

Descriptive nearest-neighbour residual correlations were 0.450921 for pH and 0.462669 for OC, showing remaining spatial residual structure. This is not a formal Moran-I statistic.

Regional state-level results are stored in `AGRIFUSION_RANDOM_FOREST_RESIDUAL_SUMMARY.csv`. Groups with few observations must not be overinterpreted.

## Artifacts

- pH model artifact: 51,255,187 bytes.
- OC model artifact: 37,893,139 bytes.
- Reload maximum absolute prediction error: 0.0 for both.
- Eight validation/OOF prediction datasets.
- Impurity and permutation importance CSVs.
- Actual/predicted and residual charts.
- Five-algorithm comparison charts.

## Test protection

No independent test predictions or test metrics were generated.

## Verification

- Host RF unit/reload suite: 5/5 passed.
- Container suite: 68 passed and 9 host-only/environment skips (77 tests discovered).
- Frontend lint and TypeScript passed.
- Isolated Node 20 Docker production build passed.
- All eight Docker services are healthy.
- Existing baseline artifacts and Phase 5 datasets were preserved.

## Recommendation

Phase 6 Step 3 can proceed to XGBoost with the same targets, 126 predictors, seed, master split and five spatial folds. The independent test must remain locked. Hyperparameter tuning should use spatial CV and validation only.
