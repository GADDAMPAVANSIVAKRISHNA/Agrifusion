# AgriFusion Phase 5 Step 4 — Multimodal Data Fusion and Feature Engineering

**Audit date:** 2026-12-10  
**Status:** Complete

## Executive summary

Phase 5 Step 4 audited and fused the existing 10,000-row Step 3 feature artifact without rerunning national extraction or modifying source data. The fused dataset contains 10,000 unique records, 209 columns, 131 leakage-checked predictor candidates, 9,713 complete all-modality records and 287 partial records.

No full-dataset scaler, imputer, PCA, statistical threshold or feature-selection step was fitted. A 131-column allowlisted predictor matrix is prepared, but no model was trained. The pH and OC targets remain priority conditional candidates. Available N and EC are secondary conditional candidates. P and K are not promoted to default baselines. Crop disease remains blocked.

## Source and nested-dataset audit

- 1,000-step manifest is a strict subset of 5,000.
- 5,000-step manifest is a strict subset of 10,000.
- 1,000-step manifest is a strict subset of 10,000.
- 10,000 source rows are unique.
- 10,000 source location groups are unique.
- 1,156 50 km spatial blocks are represented across 30 states/UTs.
- Source feature columns: 164.
- Fused feature columns: 209.
- Net deterministic additions: 45.

The source and sequence audit found zero duplicate IDs, zero infinite numeric values, zero future acquisition items and zero predictor allowlist violations.

## Deterministic feature engineering

### Sentinel-1

GRD_FLOAT sigma0 values remain in linear power for ratios and RVI. dB conversion uses `10 * log10(linear)`. The implementation preserves VV, VH, polarization ratios, RVI, dominant orbit, relative orbit, same-orbit temporal differences and 45-day summaries.

Sequence-derived additions include:

- VV/VH temporal mean, median, min, max, population standard deviation and observation count.
- RVI temporal mean, population standard deviation and observation count.

Same-orbit data is insufficient where only no-orbit or mixed-orbit observations are available; temporal features remain null rather than being fabricated.

### Sentinel-2

The pipeline retains the 10 harmonized bands and deterministic indices NDVI, EVI, SAVI, NDWI, NDMI, BSI, NDRE1, NDRE2 and CI red-edge. Sequence summaries include NDVI mean/median/min/max/std/count and NDMI/BSI temporal means.

Additional indices are not generated when the required spectral bands are absent. Reflectance scaling remains 0.0001 and red-edge/SWIR band provenance is preserved.

### Landsat

The pipeline retains six optical bands, NDVI, EVI, SAVI, NDWI, NDMI, BSI, LST, ST_QA and valid-pixel/scene counts. Native thermal support remains approximately 100 m despite 30 m distributed output pixels.

Raw LST is preserved. The usable LST column is quarantined for observations satisfying:

`ls_lst_c_mean < 0 C AND abs(ls_lst_c_mean - wx_30d_temp_mean_c) > 25 C`

This rule quarantined 10 observations. The original `ls_lst_c_mean` values remain in the dataset and are not deleted. Cold-context Jammu and Kashmir observations with differences below 25 C remain usable.

### Historical weather

ERA5-Land is retained consistently across 7/14/30/60/90-day windows. Existing summaries cover temperature, precipitation, ET0, water balance, VPD, GDD, heat exposure, humidity, radiation, wind, soil temperature and modeled soil moisture.

Deterministic differences added:

- 7-day minus 30-day temperature.
- 30-day minus 90-day temperature.
- 7-day minus 30-day precipitation.
- 30-day minus 90-day precipitation.
- 30-day minus 90-day ET0.
- 30-day minus 90-day water balance.

ERA5-Land is reanalysis data, not station measurement. All daily observations remain bounded by the sampling date.

The 830-grid-key Open-Meteo/ERA5 daily overlap calculation produced 75,073 paired observations:

| Variable | GEE minus Open-Meteo bias | MAE | RMSE |
|---|---:|---:|---:|
| 2 m mean temperature | -0.067 C | 0.773 C | 1.113 C |
| Precipitation | +0.004 mm/day | 1.559 mm/day | 5.380 mm/day |
| FAO-56 ET0 | -0.900 mm/day | 0.973 mm/day | 1.214 mm/day |
| VPD | +0.079 kPa | 0.198 kPa | 0.266 kPa |
| 0-7 cm soil temperature | +0.175 C | 1.121 C | 1.579 C |
| 0-7 cm soil moisture | -0.0062 m3/m3 | 0.0340 m3/m3 | 0.0506 m3/m3 |

Open-Meteo remains validation-only and was not mixed into the ERA5-Land training dataset.

### Terrain

Elevation, slope, northness, eastness, TRI, TPI, curvature, TWI and landform remain separate from measured soil moisture or drainage. Aspect is represented with circular components. DEM and MERIT resolution differences remain documented.

## Fusion and missing modalities

Complete all-five modality records: 9,713. Partial records: 287. No record failed across all modalities.

| Modality | Available | Missing |
|---|---:|---:|
| Sentinel-1 | 9,903 | 97 |
| Sentinel-2 | 9,879 | 121 |
| Landsat | 9,895 | 105 |
| ERA5-Land | 10,000 | 0 |
| Terrain | 10,000 | 0 |

Missing values remain null. No unavailable measurement was fabricated. Partial records remain in the fused data and target views. Missingness can be handled by model-native support or later training-fold-only imputation.

## Target baseline views

| Target | Eligible | Complete | Partial | States | 50 km blocks | Distribution |
|---|---:|---:|---:|---:|---:|---|
| pH | 10,000 | 9,713 | 287 | 30 | 1,156 | 2.500-9.847, median 7.240 |
| OC | 10,000 | 9,713 | 287 | 30 | 1,156 | 0.0035-12.600%, median 0.500% |
| Available N | 8,422 | 8,138 | 284 | 30 | 1,010 | 0.260-1794 kg/ha, median 222 |
| EC | 9,985 | 9,700 | 285 | 30 | 1,156 | 0-99.76 dS/m, median 0.300 |

Target views exist for these four targets. P and K remain scientifically separate and are not promoted to default baseline approval. No Random Forest, XGBoost or other model was trained.

## Transformer/temporal sequence inputs

The sequence artifact is 10,000 rows and contains:

- Sentinel-1: 9,903 available, median 4 observations, range 0-5.
- Sentinel-2: 9,879 available, median 7 observations, range 0-99.
- Landsat: 9,895 available, median 6 observations, range 0-24.
- Weather summaries: 10,000 available.
- Static terrain: 10,000 available.
- Genuine spatial image patches: 0.

Padding masks and observation time offsets are included. Every sequence item was checked against `item.date <= sample_date`, and no future sequence item was found.

The available data supports a temporal Transformer or 1D temporal CNN over point sequences. It does not support a scientific satellite spatial-CNN claim. Spatial patch extraction must be separately scoped and is not started here.

## Predictor quality and leakage

The fused predictor matrix contains 131 allowlisted columns. Metadata, scene IDs, dates, coordinates, IDs and grouping fields remain outside the predictor matrix.

Direct target columns and target-derived information are excluded. Co-measured laboratory properties, fertility categories, SHC aggregates, SoilGrids, raw coordinates and identifiers are denied. Future sensors/weather are denied.

Constant columns found:

- `wx_30d_valid_obs_count`
- `wx_30d_expected_obs_count`
- `wx_30d_coverage_pct`
- `wx_90d_valid_obs_count`
- `wx_90d_expected_obs_count`
- `wx_90d_coverage_pct`
- `extraction_stage`

Exact duplicate pairs include `s2_ndvi_mean` / `s2_ndvi`, several identical weather date boundaries and aliases for S1 observation counts. These should be removed or one copy suppressed in future model matrices.

Global feature scaling and imputation are prohibited before split establishment. Fitted preprocessing must use training data only.

## Multimodal ablation plan

Future experiments should compare Sentinel-2 only, Sentinel-1 only, Landsat only, weather only, terrain only, optical combination, satellite plus weather, satellite plus terrain and full multimodal. The plan is documented in [AGRIFUSION_MODALITY_ABLATION_PLAN.md](./AGRIFUSION_MODALITY_ABLATION_PLAN.md). No ablation was executed.

## Testing and operational verification

- Complete backend suite: **59/59 passed**.
- Frontend lint: passed, no warnings or errors.
- Frontend TypeScript check: passed.
- Isolated Node 20 Docker production build: passed and resolved the Windows `.next` host-lock build procedure.
- Live API health: HTTP 200.
- Live `/en` frontend: HTTP 200.
- Docker compose: API, database, Redis, MinIO, processor, ML processor, TiTiler and web all report healthy.
- No Docker volumes or database records were reset or deleted.
- No paid extraction or cloud-service charge was incurred.
- Existing Field 43 and Field 11 artifacts and application routes remain intact.

## Deliverables

- [Feature engineering configuration](./AGRIFUSION_FEATURE_ENGINEERING_CONFIG.json)
- [Feature quality report](./AGRIFUSION_FEATURE_QUALITY_REPORT.md)
- [Multimodal fusion architecture](./AGRIFUSION_MULTIMODAL_FUSION_ARCHITECTURE.md)
- [Target predictor schema](./AGRIFUSION_TARGET_PREDICTOR_SCHEMA.json)
- [Sequence input schema](./AGRIFUSION_SEQUENCE_INPUT_SCHEMA.json)
- [Modality ablation plan](./AGRIFUSION_MODALITY_ABLATION_PLAN.md)
- [Updated target readiness matrix](./AGRIFUSION_TARGET_READINESS_MATRIX.json)
- [Fused 10,000-row Parquet](./services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_fused_10000_v1.0.0.parquet)
- [Transformer-compatible sequence Parquet](./services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_transformer_sequences_10000_v1.0.0.parquet)
- [pH baseline view](./services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_ph_clean_baseline_10000_v1.0.0.parquet)
- [OC baseline view](./services/api/data/features/stage_10000_fusion_v1.0.0/agrifusion_oc_pct_clean_baseline_10000_v1.0.0.parquet)
- [Available-N and EC baseline views and provenance manifest](./services/api/data/features/stage_10000_fusion_v1.0.0/provenance_manifest.json)

## Unresolved blockers and Phase 5 Step 5 gates

1. Establish immutable spatial/temporal train, validation and test assignments before fitting preprocessing.
2. Remove exact duplicate predictor aliases and constant columns from default model matrices.
3. Decide whether partial modality records are used directly or imputed only within a training fold.
4. Resolve remaining SHC assay/depth/coordinate metadata and P/K extractant/management confounding.
5. Run target-specific spatial-block holdout evaluations; no target is promoted without independent generalization evidence.
6. Crop disease remains blocked until georeferenced, dated, verified field observations exist.
7. Spatial CNN use remains blocked until genuine image patches and spatial footprint metadata are available.

Phase 5 Step 4 is complete. Phase 5 Step 5 model baseline work is not started.
