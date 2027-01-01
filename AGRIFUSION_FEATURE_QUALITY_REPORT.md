# AgriFusion Phase 5 Step 4 feature quality report

## Dataset validated

- Primary tabular source: `agrifusion_features_10000_v1.0.0.parquet`
- Fused output: `agrifusion_fused_10000_v1.0.0.parquet`
- Rows: 10,000
- Original Step 3 columns: 164
- Fused columns: 209
- Net deterministic engineered columns: 45
- Unique sample IDs: 10,000
- Unique location groups: 10,000
- 50 km metric spatial blocks: 1,156
- Invalid numeric values: 0
- Duplicate sample IDs: 0

Strict nested manifest checks passed: 1,000 IDs are within 5,000 IDs, 5,000 IDs are within 10,000 IDs, and 1,000 IDs are within 10,000 IDs.

## Modality completeness

| Modality | Available | Missing | Missing percentage |
|---|---:|---:|---:|
| Sentinel-1 | 9,903 | 97 | 0.97% |
| Sentinel-2 | 9,879 | 121 | 1.21% |
| Landsat | 9,895 | 105 | 1.05% |
| ERA5-Land weather | 10,000 | 0 | 0.0% |
| DEM + MERIT terrain | 10,000 | 0 | 0.0% |
| Complete all five | 9,713 | 287 partial | 97.13% |

Missing Sentinel-1, Sentinel-2 and Landsat features are predominantly physical orbit/cloud/clear-pixel gaps. They are preserved as nulls with modality masks and explicit Step 3 status reasons.

## Landsat surface temperature

The live 10,000-row data contain 12 negative `ls_lst_c_mean` values. A scientifically explicit quarantine rule was applied:

`ls_lst_c_mean < 0 C AND abs(ls_lst_c_mean - wx_30d_temp_mean_c) > 25 C`

This quarantined 10 observations and preserved the original values in `ls_lst_c_mean`. `ls_lst_c_usable` is null for quarantined observations, and `ls_lst_c_quality_flag` records the reason. The remaining negative values include two physically plausible Jammu and Kashmir cold-context observations and were preserved. The two Jammu and Kashmir values were not quarantined because their air-temperature difference was below 25 C. No negative LST row was deleted.

Native Landsat thermal support remains approximately 100 m distributed on 30 m grids. No 30 m thermal pixel is interpreted as an independent 100 m measurement.

## Constant and redundant features

Constant numeric features found in the fused table:

- `wx_30d_valid_obs_count`
- `wx_30d_expected_obs_count`
- `wx_30d_coverage_pct`
- `wx_90d_valid_obs_count`
- `wx_90d_expected_obs_count`
- `wx_90d_coverage_pct`
- `extraction_stage`

These should be excluded from predictor matrices or marked as audit/provenance columns. Exact duplicate columns include `s2_ndvi_mean` and `s2_ndvi`, several identical weather date boundaries, and derived S1 observation-count aliases. Duplicate aliases must not be sent twice to a model. Other high-redundancy pairs are methodologically similar, not necessarily exact, and require training-fold-only feature selection.

No full-dataset target correlations or target-guided feature selection were used.

## ERA5-Land versus Open-Meteo

Daily cached overlap spans 830 common grid keys and 75,073 common dated observations. GEE ERA5-Land minus Open-Meteo aggregate metrics:

| Variable | Bias (GEE - Open-Meteo) | MAE | RMSE |
|---|---:|---:|---:|
| 2 m mean temperature | -0.067 C | 0.773 C | 1.113 C |
| Precipitation | +0.004 mm/day | 1.559 mm/day | 5.380 mm/day |
| FAO-56 ET0 | -0.900 mm/day | 0.973 mm/day | 1.214 mm/day |
| 2 m/near-surface VPD | +0.079 kPa | 0.198 kPa | 0.266 kPa |
| 0-7 cm soil temperature | +0.175 C | 1.121 C | 1.579 C |
| 0-7 cm soil moisture | -0.0062 m3/m3 | 0.0340 m3/m3 | 0.0506 m3/m3 |

The providers share underlying reanalysis information but use different processing and ET0 conventions. The extracted training dataset uses ERA5-Land consistently; Open-Meteo is validation-only and is not mixed at model row level.

## Target quality and coverage

| Target | Eligible | Complete | Partial | States | 50 km blocks | Distribution |
|---|---:|---:|---:|---:|---:|---|
| pH | 10,000 | 9,713 | 287 | 30 | 1,156 | 2.500-9.847, median 7.240 |
| OC | 10,000 | 9,713 | 287 | 30 | 1,156 | 0.0035-12.600%, median 0.500% |
| Available N | 8,422 | 8,138 | 284 | 30 | 1,010 | 0.260-1794 kg/ha, median 222 |
| EC | 9,985 | 9,700 | 285 | 30 | 1,156 | 0-99.76 dS/m, median 0.300 |
| Available P | 9,919 | 9,632 | 287 | 29 | 1,151 | 0.001-483.4 kg/ha, median 21 |
| Available K | 9,924 | 9,637 | 287 | 29 | 1,151 | 0.050-2356 kg/ha, median 239 |

P and K remain excluded from default baseline approval. Their extraction counts do not resolve extractant and management confounding.

## Temporal sequences

- Sentinel-1 available: 9,903; median 4 observations; range 0-5.
- Sentinel-2 available: 9,879; median 7 observations; range 0-99.
- Landsat available: 9,895; median 6 observations; range 0-24.
- No sequence item occurs after its sample date.
- Weather has summaries, not an exported daily sequence in the Step 4 sequence artifact.
- Terrain is static.
- Genuine spatial image patches: 0.
