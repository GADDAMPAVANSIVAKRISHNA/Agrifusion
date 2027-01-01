# AgriFusion Phase 5 Step 4 multimodal fusion architecture

## Inputs

The fusion pipeline reads only the existing 10,000-row Step 3 tabular and sequence Parquets. It does not rerun national satellite extraction or modify source records.

- Tabular source: 10,000 rows x 164 Step 3 columns.
- Sequence source: 10,000 rows x 3 sensor JSON sequence columns plus identity and sample date.
- Soil targets: cleaned pH, OC, available N, EC, available P and available K remain separate output columns.

## Deterministic transformation layer

This layer is reusable and does not fit dataset-wide statistics:

- Sentinel-1 linear-power ratios and RVI plus 45-day temporal mean, median, min, max, population standard deviation and observation count.
- Sentinel-2 harmonized bands and indices plus existing 45-day summaries and sequence summaries.
- Landsat optical/thermal features plus sequence summaries and explicit LST usability quarantine.
- ERA5-Land 7/14/30/60/90-day summaries plus meaningful short-minus-long differences.
- DEM/MERIT terrain features and circular aspect representation.
- Modality availability masks and padding/observation-offset metadata for sequences.

The pipeline preserves original values, nulls and provenance. Missing features are not zero-filled or fabricated.

## Fusion dataset

`agrifusion_fused_10000_v1.0.0.parquet` contains the original Step 3 fields and 45 deterministic additions. Targets remain in the file but are excluded from predictor matrices. Metadata is retained outside the predictor matrix.

Target-specific baseline views are generated for pH, OC, available N and EC. P and K are not promoted to baseline views in the target predictor matrix.

## Training-fitted preprocessing boundary

The following must remain unfitted until immutable train/validation/test splits exist:

- median/mean/KNN/model imputers,
- standard/minmax/robust scalers,
- PCA or learned embedding transformations,
- statistical outlier thresholds,
- feature selection and target correlations,
- class weights or rebalancing,
- calibration and model-specific feature encoders.

All fitted components must be learned on training rows only and applied unchanged to validation/test rows.

## Sequence representation

The sequence artifact contains JSON observation lists, counts, availability masks, padding masks and time-offsets. It is suitable for a temporal Transformer or 1D temporal CNN. It is not a spatial CNN input.

No genuine satellite neighbourhood or image patches exist in the current artifacts. Additional patch extraction would require new, separately documented imagery retrieval and spatial footprints.

## Leakage controls

- Direct targets, co-measured laboratory properties and target-derived categories are prohibited.
- Coordinates, IDs, timestamps, scene IDs and grouping fields remain metadata.
- Future acquisitions and weather observations are denied.
- SoilGrids and aggregate SHC summaries are not predictor features.
- Predictor matrices are checked against `feature_allowlist.py` before export.
