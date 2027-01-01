# AgriFusion Phase 5 Step 6 — Final Training-Readiness Report

**Audit date:** 2026-12-10  
**Status:** Phase 5 complete; no predictive model trained.

## Executive decision

Phase 5 infrastructure is complete, but unconditional model readiness is not established. The final datasets support exploratory baseline development for cleaned SHC soil pH and soil organic carbon, and conditional exploratory work for SHC available nitrogen and EC. P, K, micronutrients and crop disease remain blocked or require additional data.

This distinction preserves the difference between dataset availability and scientifically defensible prediction readiness.

## Independent dataset integrity

- Fused dataset: 10,000 rows × 209 columns.
- Master split: 10,000 rows.
- Unique sample IDs: 10,000.
- Unique location groups: 10,000.
- Duplicate sample IDs: 0.
- Infinite numeric values: 0.
- Master split: 7,000 train / 1,500 validation / 1,500 test.
- Strict nested source subsets: 1,000 within 5,000 within 10,000.
- 1,000/5,000/10,000 source datasets contain no duplicated sample IDs.

The final fused SHA-256 is `149a4eff4d3ebfb35b09cd9b2022faae5e70aa53b7028230f992ba8c6fae80f6`. The sequence SHA-256 is `0132cb4d2db1965c058026ab21fb799db73d3c778ab5ef0ff93ae68ddd46a8fb`. The master manifest SHA-256 is `12fcbee69f327247e1da848e29da98b418d6eac7cd3bab2ce7b070d2028154de`.

## Predictor reduction

The 131 Step 4 candidate predictors became 126 final predictors:

1. `ls_lst_c_mean` was replaced by `ls_lst_c_usable`, which quarantines 10 extreme negative-LST observations.
2. `s1_vh_observation_count`, `s1_rvi_observation_count`, and `s1_vv_observation_count` duplicate `s1_scene_count_45d`.
3. `s2_ndvi_observation_count` duplicates `s2_clear_scene_count_45d`.

The final matrix contains 126 predictor names, with no target, identifier, coordinate, block, scene, timestamp, co-assay or target-derived column.

## Target readiness

| Target | Classification | Train | Validation | Test | Eligible | Main limitation |
|---|---|---:|---:|---:|---:|---|
| Soil pH | Ready for exploratory baseline model development | 7,000 | 1,500 | 1,500 | 10,000 | SHC reagent/ratio/depth/GPS accuracy not stored |
| Organic carbon | Ready for exploratory baseline model development | 7,000 | 1,500 | 1,500 | 10,000 | Walkley-Black/combustion method and depth unknown |
| Available nitrogen | Conditionally suitable | 5,849 | 1,311 | 1,262 | 8,422 | Available-N method and fertilizer/management history missing |
| Electrical conductivity | Conditionally suitable | 6,989 | 1,498 | 1,498 | 9,985 | Extraction ratio and irrigation/water-table context missing |
| Phosphorus | Requires additional data | 6,927 | 1,497 | 1,495 | 9,919 | Olsen/Bray method, fertilizer history and cross-validation data missing |
| Potassium | Requires additional data | 6,930 | 1,497 | 1,497 | 9,924 | Exchangeable-K method/management and independent reference missing |
| Sulphur, Zn, Fe, Cu, Mn, B | Requires additional data | — | — | — | Not finalized in 10k target views | Extractant, trace-nutrient and laboratory uncertainty remain |
| Crop disease risk | Currently unsuitable | 0 | 0 | 0 | 0 verified field labels | No GPS-diagnosed field disease observations |

## Spatial leakage

- Shared sample IDs: 0.
- Shared location groups: 0.
- Shared 50 km blocks: 0.
- Shared ERA5-Land grid cells: 49 train-validation, 37 train-test, 30 validation-test.
- Minimum cross-split nearest-neighbour distance: 0.417 km train-validation, 0.440 km train-test, 0.929 km validation-test.
- No 30 m/100 m exact-neighbour rows were found across split pairs.
- A 50 km unit is a pragmatic block, not complete proof against spatial autocorrelation.

No post-hoc buffer exclusions were applied. Neighbouring block dependence remains a documented residual risk.

## Temporal leakage

- No future satellite acquisition or weather observation is reported in source audits.
- No future sequence item is present.
- Only calendar sampling dates are available, so same-day satellite acquisitions or daily weather observations may have occurred before or after the actual soil sampling time.
- The recommended future rule is a prior-day cutoff or a documented exact sampling timestamp.
- The temporal holdout starts at 2024-06-06 and contains 2,422 records.
- The combined primary-test and temporal holdout contains 417 records.
- Long-term temporal generalization remains unestablished for 2023-2024 data.

## Preprocessing and model input readiness

- Median imputation and missingness indicators are prepared only for training rows.
- Standard and robust scaling are training-fold-only components.
- Landform one-hot encoding uses unknown-category ignore.
- Constant feature removal and feature selection are training-fold-only.
- A smoke test fitted imputers, scalers and categorical encoding on 7,000 training rows; no validation/test rows were supplied.
- Five spatial CV folds contain 1,400 records each.
- Preprocessing must be fitted independently inside each CV training fold.

The baseline interfaces support mean/median, linear/Ridge, Random Forest and future XGBoost. XGBoost is not yet installed in the current Python environment.

## Temporal sequence and architecture readiness

- 10,000 sequence rows aligned exactly to 10,000 master sample IDs.
- S1: 9,903 available sequences, 3 feature dimensions.
- S2: 9,879 available sequences, 3 feature dimensions.
- Landsat: 9,895 available sequences, 2 feature dimensions.
- Padding masks, observation offsets and modality masks are preserved.
- Genuine spatial image patches: 0.

A temporal Transformer or 1D temporal CNN is technically supported. A spatial CNN or Transformer-CNN with satellite image patches is not supported and would require a new extraction architecture and user-approved scope.

## Multitask readiness

Joint pH/OC/available-N/EC availability:

- 8,411 records.
- 5,842 train.
- 1,309 validation.
- 1,260 test.

A masked multihead output can be prepared, but exact loss weighting and cross-task attention gains remain untested.

## Hardware feasibility

- 16 logical CPUs / 8 physical CPUs.
- 13.86 GB RAM.
- 201.37 GB free disk.
- CPU-only Torch 2.15.0.
- No CUDA/NVIDIA GPU.
- Random Forest and linear baselines are feasible.
- XGBoost needs compatible environment installation.
- Small CPU PyTorch/temporal Transformer prototypes are feasible.
- GPU is recommended for broad Transformer tuning.
- Genuine spatial CNN training is not possible with the present point data.

## Verification

- Container suite: 67 passed and 1 environment-only preprocessing test skipped because PyArrow/pandas are host-only in the API image.
- Host Step 6 suite: 5/5 passed, including the preprocessing smoke test.
- Frontend lint and TypeScript passed.
- Isolated Node 20 Docker build passed.
- All eight Docker services reported healthy.
- Field 43 retains 255 raster layers, 13 SAR observations, 14 Landsat observations and 368 weather rows.
- Field 11 retains 71 raster layers, 8 SAR observations, 14 Landsat observations and 366 weather rows.
- Database/volumes were not reset and no records were changed.
- No model was trained or hyperparameter optimization executed.

## Phase 6 recommendation

Recommended first Phase 6 step:

1. Establish mean/median baselines.
2. Then Ridge/linear regression.
3. Run pH and OC exploratory spatial-CV Random Forest and XGBoost baselines.
4. Add available N and EC only after controlled conditional-baseline interpretation.
5. Do not unlock P, K, micronutrients or crop disease until their additional-data blockers are resolved.
