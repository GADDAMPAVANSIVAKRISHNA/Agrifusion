# AgriFusion modality ablation plan

This plan defines future Step 5 or later experiments. No model is trained in Step 4.

## Experiment configurations

| Experiment | Predictor groups |
|---|---|
| Sentinel-2 only | S2 bands, indices, 45-day summaries and deterministic S2 temporal summaries |
| Sentinel-1 only | S1 backscatter, ratios, RVI, same-orbit differences and 45-day summaries |
| Landsat only | Landsat optical bands/indices, usable LST, ST_QA and 60-day summaries |
| Weather only | ERA5-Land 7/14/30/60/90-day summaries and short-minus-long differences |
| Terrain only | DEM/MERIT elevation, slope, circular aspect, TRI, TPI, curvature, TWI and landform |
| Optical combination | Sentinel-2 plus Landsat optical and usable Landsat thermal features |
| Satellite plus weather | S1 plus S2 plus Landsat plus weather |
| Satellite plus terrain | S1 plus S2 plus Landsat plus terrain |
| Full multimodal | S1 plus S2 plus Landsat plus weather plus terrain |

## Evaluation requirements

- Split first by immutable spatial groups and independent geographic/temporal holdouts.
- Exclude target columns and denylisted co-measurements.
- Preserve modality availability masks and test complete and partial subsets separately.
- Fit imputation and scaling only on the training partition.
- Compare only held-out MAE/RMSE/calibration and uncertainty, with 95% confidence intervals where feasible.
- Repeat each configuration with the same target-specific rows and fold IDs.
- Report whether gains exceed predeclared regional and temporal uncertainty margins.

Partial modalities may be used when the candidate model supports missing values directly or after training-fold-only imputation. Complete-case comparisons must be reported separately.

No ablation may introduce future observations or synthetic disease labels.
