# AgriFusion Phase 5 Step 5 — Training, Validation and Testing Dataset Preparation

**Audit date:** 2026-12-10  
**Status:** Complete

## Executive summary

Phase 5 Step 5 prepared reproducible spatial, temporal and cross-validation structures without training a model or fitting held-out preprocessing. The primary partition uses whole 50 km `EPSG:7755` blocks under seed `42`:

- Training: 7,000 records.
- Validation: 1,500 records.
- Testing: 1,500 records.

All 10,000 records have unique sample IDs and location groups. No 50 km block, location group or sample ID crosses the primary partitions. The split retained 9,713 complete records and 287 partial multimodal records. Landsat values below 0 C remain raw in source columns and 10 suspicious observations are quarantined in the usable thermal feature.

No target is promoted to unconditional model-training readiness. P and K remain separate and disease remains blocked.

## Source validation

The final source is [agrifusion_fused_10000_v1.0.0.parquet](./services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet):

- Rows: 10,000.
- Fused columns: 209.
- Unique sample IDs: 10,000.
- Unique location groups: 10,000.
- 25 km metric blocks: 3,427.
- 50 km metric blocks: 1,156.
- 100 km metric blocks: 345.
- States: 30.
- Districts: 630.
- Sampling date range: 2023-04-15 to 2024-09-26.
- Complete all modalities: 9,713.
- Partial modalities: 287.
- No infinite numeric values or duplicate sample IDs.

The sequence dataset remains independently aligned: 10,000 rows and 20 columns, with 9,903 S1, 9,879 S2 and 9,895 Landsat available sequences.

## Spatial block strategy

The 25, 50 and 100 km block sizes were evaluated at an exact 70/15/15 record ratio:

| Block size | Train blocks | Validation blocks | Test blocks | Records |
|---|---:|---:|---:|---:|
| 25 km | 1,809 | 809 | 809 | 7,000 / 1,500 / 1,500 |
| 50 km | 690 | 233 | 233 | 7,000 / 1,500 / 1,500 |
| 100 km | 202 | 72 | 71 | 7,000 / 1,500 / 1,500 |

The 50 km strategy was selected as the primary candidate: it avoids the sparse 25 km cells while retaining finer geographical flexibility than 100 km blocks.

## Leakage audit

Primary split audit results:

- Shared sample IDs: 0.
- Shared location groups: 0.
- Shared selected 50 km blocks: 0.
- Shared weather grid cells: 49 train-validation, 37 train-test and 30 validation-test.
- Minimum train-validation nearest-point distance: approximately 0.417 km.
- Minimum train-test nearest-point distance: approximately 0.440 km.
- Minimum validation-test nearest-point distance: approximately 0.929 km.
- Median nearest-point distance: approximately 48.874 km train-validation, 48.488 km train-test and 31.230 km validation-test.
- Points within 30 m across split pairs: 0.
- Points within 100 m across split pairs: 0.
- Primary sensor extraction neighbourhood exclusion buffer: 0 km; no records were removed by a post-hoc buffer.

Shared 50 km blocks are fully isolated, but 0.417-0.929 km minimum cross-split distances indicate neighbouring-location dependence may remain across block boundaries. Shared weather grid cells are intentionally retained and reported because they can affect environmental features.

## Regional holdout

An exploratory agroclimatic regional holdout reserves:

- Western Himalayas.
- Island Humid Tropics.

It contains 570 records and is not the primary test set. It is not modified based on model performance.

## Temporal holdout

The latest-date 15% of unique dates begins at `2024-06-06` and contains 2,422 records. The intersection with the primary test partition contains 417 records.

The 2023-2024 period is too short to claim multi-year temporal generalization. No future satellite, weather or sequence item is assigned to historical samples.

## Target-specific data preparation

| Target | Eligible | Train | Validation | Test | Complete | Partial |
|---|---:|---:|---:|---:|---:|---:|
| pH | 10,000 | 7,000 | 1,500 | 1,500 | 9,713 | 287 |
| Organic carbon | 10,000 | 7,000 | 1,500 | 1,500 | 9,713 | 287 |
| Available nitrogen | 8,422 | 5,849 | 1,311 | 1,262 | 8,138 | 284 |
| EC | 9,985 | 6,989 | 1,498 | 1,498 | 9,700 | 285 |
| Available phosphorus | 9,919 | 6,927 | 1,497 | 1,495 | 9,632 | 287 |
| Available potassium | 9,924 | 6,930 | 1,497 | 1,497 | 9,637 | 287 |

The target views inherit exactly the master split assignments. P and K are included only for documented assessment and not default baseline approval.

## Predictors and leakage controls

The final default predictor matrix contains 126 columns after removing:

- Raw `ls_lst_c_mean`, in favour of `ls_lst_c_usable`.
- Exact duplicate observation-count aliases.
- Target and identifier/coordinate metadata.

The matrix excludes:

- pH, OC and all co-measured soil targets.
- Coordinates and location/group identifiers.
- Scene IDs, acquisition provenance and status/reason JSON.
- SoilGrids predictions and SHC village/district aggregates.
- Future acquisitions and weather observations.

Independent validation found zero prohibited predictor columns.

## Preprocessing

Preprocessing is designed for future use only:

- Median imputation and missingness indicators.
- Standard and robust scaling.
- One-hot landform encoding.
- Constant and training-fold-only feature selection.
- Optional target transformations fitted on training targets.

No complete-dataset scaler, imputer or feature selector was fitted. The independent test and validation partitions are never consumed by preprocessing statistics.

Five cross-validation folds operate inside the 7,000-row training partition:

| Fold | 50 km blocks | Records |
|---|---:|---:|
| 0 | 137 | 1,400 |
| 1 | 138 | 1,400 |
| 2 | 138 | 1,400 |
| 3 | 138 | 1,400 |
| 4 | 139 | 1,400 |

Preprocessing must be refitted inside each CV fold.

## Complete and partial modalities

Primary splits retain:

- Train: 6,823 complete, 177 partial.
- Validation: 1,446 complete, 54 partial.
- Test: 1,444 complete, 56 partial.

Partial records are preserved. Missing sensor observations are not fabricated. Missing modality and feature-level masks remain available.

## Transformer sequence readiness

The sequence split view contains all 10,000 rows and aligns one-to-one with the master split manifest. S1 has 9,903 available sequences, S2 9,879 and Landsat 9,895.

Sequence ordering and offsets remain bounded by sample dates. No future sequence item is present. The reusable sequence interface supports padding masks, availability masks and time offsets. It is suitable for a temporal Transformer or 1D temporal CNN, not a spatial CNN.

Genuine spatial image patches: 0.

## Modality ablation

Consistent split assignments support future S1-only, S2-only, Landsat-only, weather-only, terrain-only, optical, satellite, satellite-plus-weather, satellite-plus-terrain and full-multimodal comparisons. No ablation model was trained.

## Testing and operational verification

- Phase 5 Step 5 split tests: pass.
- Complete backend suite: **63/63 passed**, including 4 new Phase 5 Step 5 split tests.
- Frontend lint: passed with no warnings or errors.
- Frontend TypeScript: passed.
- Isolated Node 20 Docker production build: passed.
- All eight Docker services remain healthy.
- Database and volumes remain unchanged.
- No custom model was trained.

## Deliverables

- [Spatial split configuration](./AGRIFUSION_SPATIAL_SPLIT_CONFIG.json)
- [Master split manifest](./services/api/data/features/stage_10000_splits_v1.0.0/AGRIFUSION_MASTER_SPLIT_MANIFEST.parquet)
- [Split distribution report](./AGRIFUSION_SPLIT_DISTRIBUTION_REPORT.md)
- [Spatial leakage audit](./AGRIFUSION_SPATIAL_LEAKAGE_AUDIT.json)
- [Temporal holdout report](./AGRIFUSION_TEMPORAL_HOLDOUT_REPORT.md)
- [Preprocessing configuration](./AGRIFUSION_PREPROCESSING_CONFIG.json)
- [Cross-validation configuration](./AGRIFUSION_CROSS_VALIDATION_CONFIG.json)
- [Target dataset manifest](./AGRIFUSION_TARGET_DATASET_MANIFEST.json)
- [Sequence split manifest](./AGRIFUSION_SEQUENCE_SPLIT_MANIFEST.json)
- [Target readiness matrix](./AGRIFUSION_TARGET_READINESS_MATRIX.json)
- [Split provenance manifest](./services/api/data/features/stage_10000_splits_v1.0.0/provenance_manifest.json)
- [Split checksum manifest](./services/api/data/features/stage_10000_splits_v1.0.0/checksums_sha256.json)

## Remaining limitations and Phase 5 Step 6 gates

1. A 50 km block is a pragmatic initial unit, not proof that all spatial dependence ends at 50 km.
2. The primary test set lacks some small-state coverage and includes natural regional differences.
3. The temporal holdout spans 2023-2024; it cannot establish multi-year generalization.
4. Assay depth and reagent-method heterogeneity remain unresolved for pH and OC.
5. P and K remain withheld from default baseline approval.
6. Preprocessing and feature selection require immutable folds and must be implemented inside future training code.
7. Genuine spatial CNN inputs remain unavailable.

Phase 5 Step 5 is complete. No Phase 5 Step 6 model training or hyperparameter optimization is started.
