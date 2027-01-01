# AgriFusion Phase 6 Step 3 — XGBoost Model Development

**Completion date:** 2026-12-11  
**Status:** Complete; independent test set remains locked.

## Executive summary

Fixed-configuration XGBoost 500-round regressors were trained for soil pH and soil organic carbon. Both used the existing 7,000-row training partition, 1,500-row validation partition, 126 predictors and five spatial folds. The independent test set was not loaded or used.

Validation results:

| Target | MAE | RMSE | R2 | Mean bias |
|---|---:|---:|---:|---:|
| pH | 0.529664 pH units | 0.686525 pH units | 0.423204 | -0.092297 pH units |
| OC | 0.264861 percentage points | 0.407234 percentage points | 0.122199 | -0.001193 percentage points |

XGBoost did not improve on Random Forest validation metrics.

## Environment

- Python 3.11.9.
- XGBoost 3.2.0.
- CPU hist tree method.
- 16 logical CPUs / 8 physical.
- 13.86 GB RAM.
- 461.53 MB measured process peak RSS during the final run.
- No GPU or CUDA.

## Fixed configuration

- objective: reg:squarederror.
- n_estimators: 500.
- learning_rate: 0.05.
- max_depth: 5.
- min_child_weight: 5.
- subsample: 0.8.
- colsample_bytree: 0.8.
- reg_alpha: 0.1.
- reg_lambda: 1.0.
- gamma: 0.
- tree_method: hist.
- device: cpu.
- seed: 42.
- n_jobs: -1.

## Spatial cross-validation

pH pooled OOF: MAE 0.551392, RMSE 0.717262, R2 0.561879.

OC pooled OOF: MAE 0.286777, RMSE 0.513453, R2 0.127136.

The CV folds contain 5600 training and 1400 validation records at each fold.

## Comparison with all previous algorithms

| Target | Algorithm | MAE | RMSE | R2 |
|---|---|---:|---:|---:|
| pH | Mean | 0.804820 | 0.971443 | -0.154900 |
| pH | Median | 0.705625 | 0.907206 | -0.007212 |
| pH | Linear | 0.582962 | 0.757593 | 0.297605 |
| pH | Ridge | 0.581682 | 0.756291 | 0.300017 |
| pH | Random Forest | 0.521346 | 0.683360 | 0.428509 |
| pH | XGBoost | 0.529664 | 0.686525 | 0.423204 |

| Target | Algorithm | MAE | RMSE | R2 |
|---|---|---:|---:|---:|
| OC | Mean | 0.307966 | 0.439307 | -0.021516 |
| OC | Median | 0.271018 | 0.438819 | -0.019247 |
| OC | Linear | 0.275208 | 0.409792 | 0.111135 |
| OC | Ridge | 0.274135 | 0.409557 | 0.112156 |
| OC | Random Forest | 0.260737 | 0.403454 | 0.138419 |
| OC | XGBoost | 0.264861 | 0.407234 | 0.122199 |

XGBoost versus Random Forest:

- pH MAE change: +0.008318 pH units / 1.60% worse.
- pH RMSE change: +0.003165 pH units / 0.46% worse.
- pH R2 change: -0.005306.
- OC MAE change: +0.004124 percentage points / 1.58% worse.
- OC RMSE change: +0.003780 percentage points / 0.94% worse.
- OC R2 change: -0.016220.

## Paired comparison

For 1,500 identical validation records:

- pH RF wins 780, XGBoost wins 720.
- OC RF wins 789, XGBoost wins 711.
- Mean paired MAE differences (XGBoost minus RF): +0.008318 pH and +0.004124 percentage points.
- Block-bootstrap 90% intervals cross zero for both targets.

No statistically supported paired superiority is claimed.

## Training versus validation gaps

| Target | Training MAE | Validation MAE | MAE gap | Training R2 | Validation R2 |
|---|---:|---:|---:|---:|---:|
| pH | 0.242710 | 0.529664 | 0.286955 | 0.913653 | 0.423204 |
| OC | 0.134758 | 0.264861 | 0.130103 | 0.874865 | 0.122199 |

The substantial gaps indicate overfitting or spatial distribution shift.

## Interpretability

Gain, weight and cover importance tables are preserved with transformed feature names. These are model-local split statistics and are not causal evidence. The most meaningful model-comparison use is to compare XGBoost/RF patterns and future ablations, not to infer modality improvement.

## Artifacts

- pH XGBoost native JSON: 1,652,920 bytes.
- OC XGBoost native JSON: 1,444,341 bytes.
- Reload maximum absolute prediction error: 0.0.
- Training time: pH 29.625661 s, OC 28.531199 s.
- Validation and OOF prediction Parquet files.
- Gain/weight/cover feature importance.
- Actual/predicted, residual and comparison charts.

## Test protection

No independent test predictions or test metrics were generated.

## Verification

- XGBoost synthetic and reload tests: 4/4 passed.
- Host RF/XGBoost suite: RF 5/5 remains and XGBoost 4/4 passed.
- Container suite: 68 passed and 13 host-only/environment skips (81 tests discovered).
- Frontend lint and TypeScript passed.
- Isolated Node 20 production build passed.
- All eight Docker services are healthy.
- Existing baseline and RF artifacts remain unchanged.

## Recommendation

Proceed to Phase 6 Step 4 with controlled spatial-CV hyperparameter optimization. The fixed XGBoost configuration is not superior to RF on validation evidence. Any tuning must be conducted inside training/CV only and preserve the independent test lock.
