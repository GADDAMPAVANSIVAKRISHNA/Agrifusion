# AgriFusion model evaluation protocol

## Locked splits

- Training: 7,000 rows.
- Validation: 1,500 rows.
- Independent test: 1,500 rows.
- Split seed: 42.
- Spatial unit: EPSG:7755 50 km blocks.
- The test set must remain locked until model selection and tuning are complete.

## Metrics

For every soil regression target report:

- MAE.
- RMSE.
- R-squared only with the exact held-out population documented.
- Mean prediction bias.
- Quantile or bootstrapped uncertainty intervals.
- Spatially grouped regional MAE/RMSE.
- Residual spatial autocorrelation.
- Residual by state/agroclimatic region/date/season.
- Complete-case and partial-modality results separately.

R-squared is a secondary metric where distribution and support differ. It must not replace MAE/RMSE.

## Baseline comparisons

- Mean reference.
- Median reference.
- Ridge or linear regression.
- Random Forest.
- XGBoost.
- Optional single-modality models.
- Full multimodal model.

No predictive performance metrics are generated in Phase 5.

## Spatial and temporal controls

Use the five 50 km spatial CV folds only inside the training partition. Preprocessing and feature selection must be refitted in every fold. Keep validation/test data out of fold diagnostics used for model selection.

Report the independent test result once per final model family. Do not return to the test set for post-test tuning.

Temporal holdout work is exploratory because the source period is limited to 2023-2024.
