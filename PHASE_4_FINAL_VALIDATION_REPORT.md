# AgriFusion Phase 4 — Step 6 Final Validation Report

**Audit date:** 2026-12-10  
**Repository:** OpenFarm / AgriFusion  
**Disposition:** Phase 4 Step 6 integration and validation checks are complete. This is **not** approval to begin model training: no target is currently classified as ready for baseline model development.

## Executive summary

The existing OpenFarm integrations were inspected against their stored data, extraction code, prior integration reports, and regression tests. An SHC cycle/date inconsistency was found and guarded against: cycle-mismatched, unknown, missing, year-only, invalid, or future dates cannot be used as subannual feature cutoffs. The 300-row multimodal pilot was produced as Zstandard Parquet and verified against its schema and provenance checksums.

The software regression suite passed **39/39 tests**. The production frontend build, lint, and TypeScript checks passed in the Node 20 build environment (two existing React-hook warnings). At final live checks, the API health endpoint and frontend returned HTTP 200, OpenAPI exposed 76 routes, and all eight Docker services reported healthy. No database rows were changed, no volumes were reset or deleted, no model was trained, and no paid data service was used.

The key scientific blocker is label quality/independence, not feature integration: SHC sample methods, per-row depth, and verified coordinate accuracy are incomplete; WoSIS is small, mostly legacy-dated, and often spatially uncertain; village aggregates may overlap point-survey lineage; and satellite/weather completeness is partial. Consequently, model-readiness classifications remain conditional or require additional data.

## Scope and evidence

Reviewed the scientific corrections and prior integration reports, locating the WoSIS report as `PHASE4_STEP1_WOSIS_INTEGRATION_REPORT.md`. Also inspected the data manifests, database records and migration state, feature extraction code, API, frontend, Docker health, and regression coverage. Dataset inventory counts below are stored records/layers, not independent samples or proof of model suitability.

| Dataset | Stored inventory and coverage | Source, licensing, resolution, and intended role |
|---|---|---|
| Sentinel-1 C-band SAR | 21 verified field observations and 63 associated raster layers; partial coverage of the two audited named fields. | Copernicus Sentinel data is free/open; Planetary Computer RTC assets identify CC BY 4.0. Preserve provider attribution. RTC pixel spacing is 10 m, with coarser effective radar resolution. Backscatter and derived ratios/RVI are environmental proxies, not soil assays. |
| Sentinel-2 MSI L2A | 179 index rasters; acquisition dates are stored per raster. Field 43 has 35 distinct dates; the audited 0.9778 ha Field 11 has one. | Copernicus Sentinel data is free/open; preserve attribution and provider asset terms. Native bands are 10 m or 20 m. Optical features are cloud-sensitive proxies. Point-level pilot extraction currently includes NDVI only. |
| Landsat 8/9 Collection 2 Level-2 | 28 observations, 14 per each of the two named fields. | USGS science products are public domain; retain USGS attribution and verify provider redistribution metadata. Optical delivery is 30 m; TIRS thermal native support is approximately 100 m although distributed on a 30 m grid. |
| ISRIC WoSIS India | 142 sites, 221 profiles, 9,456 observations, 1,192 horizons; 216 stored records pass the positional eligibility threshold. Sampling years 1963–2014. | Cleaned source snapshot contains CC BY 4.0, CC BY 3.0, CC0 1.0, and US public-domain records; non-commercial records are excluded. Point/profile support; coordinate uncertainty varies substantially. Use as method-tagged measured observations, not as interchangeable nutrient labels. |
| India Soil Health Card / SLUSI points | 5,181,660 stored rows; 4,452,391 pass the table's base ML-eligibility flag. Coverage is India-wide in source fields; per-row coordinate accuracy is not independently verified. | Local audited snapshot is labeled CC0-1.0; confirm current upstream terms before redistributing later snapshots. GPS point rows, but sample depth/method and numeric horizontal accuracy are not adequately represented. |
| SHC / SLUSI village aggregates | 374,146 village-level rows, all `has_gps=false`; cycles 2023–24 and 2024–25. | NDSAP / Government of India open-data terms are recorded locally; confirm dataset-specific redistribution terms. Aggregated statistics are not point observations and are excluded from point-label training. |
| ISRIC SoilGrids | 2 profiles and 12 modeled soil-layer records. | CC BY 4.0; 250 m modeled prediction surfaces. Environmental/contextual estimates only; never independent measured ground truth. Potential training-observation overlap must be investigated before use as same-target features. |
| Open-Meteo / ERA5-Land historical weather | 734 stored daily rows: 638 Open-Meteo, 95 ERA5-Land archive, and one forecast/future row. This is field-level operational history, not national coverage. | ERA5/ERA5-Land source terms require attribution; Open-Meteo API terms depend on use. Grid/reanalysis estimates, approximately 11 km for ERA5-Land and 28 km for ERA5, not station measurements. Review applicable terms before production-scale calls. |
| Copernicus DEM GLO-30 | 2 stored field-level terrain records. | Copernicus DEM Free Open License; preserve attribution and vertical datum. 30 m input, reprojected to local UTM for terrain calculations. Static terrain proxies, not measured drainage or soil moisture. |
| Other operational/supporting data | Database audit found 24 field rows and 326 raster layers across supported products. Boundary audit found 119 detected boundaries and 24 accepted boundaries. No crop-disease observation table was found. | Boundary models, field polygons, and raster layers are supporting operational inputs, not soil measurements or verified disease labels. Licenses vary by source/model and must remain attached to each asset. |

Temporal coverage and licenses are source-specific; field observations do not imply continuous national sensor coverage. The detailed feature/quality inventory is in [AGRIFUSION_DATASET_INVENTORY.json](./AGRIFUSION_DATASET_INVENTORY.json).

## Soil data validation

### SHC / SLUSI

- The 5,181,660 row count is not an independent sample count. There are 3,285,643 exact coordinate pairs; 2,333,276 rows belong to repeated-coordinate groups (1,896,017 are rows beyond the first at those coordinates). Repeated cycles and samples must remain grouped. One stored coordinate is outside broad India bounds.
- 699,784 rows have missing sampling dates. There are 78 dates from 2020–2022 assigned to the 2023–24 cycle and one future date, 2027-03-17, also outside that cycle. All 733,193 dated 2024–25 records and the valid 2023/2024 dates in 2023–24 fall within the reported cycle-year ranges.
- Per-row assay methods, lab protocols, sample depth, and independently verified coordinate accuracy are not available in the point schema. The pilot's 0–15 cm SHC depth is an **assumption**, not a per-record observation.
- Village aggregates have no GPS and may share survey lineage with point records. Their overlap cannot be resolved from available keys; they were not joined to point samples or counted as independent labels.
- Source-reported values and target-specific invalid/zero/outlier masks remain distinct. Base eligibility is not a guarantee of valid assay, location, temporal match, or independence.

### WoSIS

- Horizons contain 646 exact-day dates, 534 year-only dates, and 12 missing/other dates. Only 43 of 221 profiles are reported at circa 100 m positional uncertainty; 15 are in the 1–10 km category and 163 exceed 10 km. Only 216 records pass the stored positional eligibility threshold.
- Sampling methods, replicate counts, date precision, and uncertainty are retained. The strict feature cutoff rejects year-only/missing dates and prevents pre-launch observations from matching modern satellite scenes.
- WoSIS total N is not SHC available N; P retention is not plant-available Olsen/Bray P; exchangeable K is absent. pH reagents and EC extraction ratios are kept distinct.
- SoilGrids predictions are not added as measured labels.

### Target-label counts and interpretation

SHC “base eligible” below is the stored table flag, not a fully quality-screened or independent training count. WoSIS counts are source measurements and methods remain separate.

| Property | SHC stored values / base-eligible rows | WoSIS available measurements | Readiness |
|---|---:|---|---|
| pH | 5,160,419 / 4,452,391 | 896 pH-H2O, 278 pH-CaCl2, 262 pH-KCl | Conditional; do not pool reagents. |
| Organic carbon | 5,156,937 / 4,452,391 | 1,102 SOC rows across 201 profiles | Conditional; SHC percent and WoSIS g/kg/methods are not pooled automatically. |
| Nitrogen | SHC available N: 4,301,363 / 3,776,286 | 231 total-N rows across 47 profiles | Conditional for SHC available N only; WoSIS total N is incompatible. |
| Phosphorus | SHC available P: 5,147,729 / 4,428,088 | 62 P-retention rows across 7 profiles | Requires more data; P retention is not available P. |
| Potassium | SHC available K: 5,157,125 / 4,434,313 | 0 WoSIS exchangeable-K rows | Requires more data; management and assay metadata are needed. |
| Electrical conductivity | 5,159,186 / 4,450,058 | 137 (1:2), 311 (1:2.5), 296 saturated-paste rows | Conditional, method-specific only. |
| Sulphur | 4,867,088 / 4,278,334 | 0 comparable WoSIS rows | Requires more data. |
| Zinc | 5,021,921 / 4,401,418 | 0 comparable WoSIS rows | Requires more data. |
| Iron | 5,000,827 / 4,404,671 | 0 comparable WoSIS rows | Requires more data; spectral response is not proof of available-iron prediction. |
| Copper | 4,959,535 / 4,359,430 | 0 comparable WoSIS rows | Requires more data. |
| Manganese | 4,997,662 / 4,403,737 | 0 comparable WoSIS rows | Requires more data. |
| Boron | 4,292,940 / 3,770,341 | 0 comparable WoSIS rows | Requires more data; high flagged-zero/outlier count. |

Other WoSIS properties include texture, CEC/ECEC, bulk density, and water retention, with sparse and method-sensitive coverage. The per-target audit, including pilot-specific counts and limitations, is in [AGRIFUSION_ML_READINESS_REPORT.md](./AGRIFUSION_ML_READINESS_REPORT.md).

## Satellite and environmental feature validation

- **Sentinel-1:** dB is converted to linear power before ratio/RVI calculations; provider-aware preprocessing avoids double processing. Orbit, nodata, and speckle handling are regression-tested. Backscatter responds to geometry, surface roughness, moisture, and canopy; it is not direct nutrient/disease ground truth.
- **Sentinel-2:** optical scaling, cloud/invalid masking, and index registration are tested. The point-level pilot stores NDVI only; additional field-level indices are not silently treated as point features.
- **Landsat:** Collection 2 scaling/offsets, QA_PIXEL/QA_RADSAT, nodata, and double-scaling guards are tested. Thermal pixel calculations use approximately 100 m native support, not independent 30 m thermal measurements.
- **Weather:** trailing weather windows are bounded by the sample date; the future/forecast row is excluded by extraction logic and regression tests. The flattened pilot does not retain every daily weather source timestamp, so a per-window future-observation count cannot be computed from that table. No claim is made that it was independently counted per pilot row.
- **Terrain:** metrics are calculated after local UTM reprojection; Horn slope/aspect and terrain-wetness behavior are covered by tests. Terrain is static and subject to source resolution/support limits.
- **Historical eligibility:** no future Sentinel-1, Sentinel-2, or Landsat acquisition date was found among the 300 rows. SHC cycle/date guards prevent anomalous dates from serving as cutoffs. Landsat thermal native-resolution handling and the historical WoSIS date guard remain covered by regressions.

## Expanded multimodal pilot

The final cohort contains 200 SHC points and 100 WoSIS horizons. It was limited to 300 rather than the 1,000-row ceiling because point-by-point remote extraction was slow and subject to provider/API limits; the run used checkpointing and resumed/canonicalized records. It spans 30 SHC states, three SHC cycle categories (14 rows from 2017–19, 114 from 2023–24, 72 from 2024–25), and varied WoSIS depth and positional uncertainty. It is an availability/eligibility pilot, not a statistically representative national sample.

| Outcome | Rows | Interpretation |
|---|---:|---|
| Complete (all five environmental modalities plus soil label) | 117 | 39.0% |
| Partial modality availability | 90 | 30.0% |
| Excluded / terrain-only / imprecise / pre-satellite | 93 | 31.0% |
| Failed across all external modalities | 0 | 20 Sentinel-1 raster reads failed individually (19 read failures and one HTTP 403). |

| Modality | Available / 300 | Missing |
|---|---:|---:|
| Sentinel-1 | 159 | 47.00% |
| Sentinel-2 point NDVI | 141 | 53.00% |
| Landsat | 157 | 47.67% |
| Historical weather windows | 207 | 31.00% |
| Terrain | 296 | 1.33% |

SHC has 186 cycle/date-eligible rows; 14 missing-date rows are ineligible. WoSIS has 21 exact-day and 79 year-only dates; none meet both strict date and spatial rules. Its exact-day rows have 1–10 km or greater positional uncertainty; all circa-100 m pilot rows have year-only dates. Target-specific SHC counts and WoSIS zero-eligible results are recorded in the readiness report and manifest.

The final resumable extraction pass took 506.66 seconds; checkpoint canonicalization took 6.75 seconds and reused all 300 records without further remote calls. These timings do not include earlier interrupted trial time. Modality missing percentages overlap and must not be added as unique excluded rows.

The final Parquet contains **300 rows × 116 columns**, 300 unique sample IDs, Zstandard compression, and per-source target columns. The schema fields exactly match the Parquet fields. The Parquet SHA-256 is `f5234b967c055293f822a7439c46376cdceaba0bde9f88c812a3838e3df65fd1`; the manifest records the configuration, source/code/schema hashes, source licenses, counts, nulls, and temporal policy. Credential-pattern scan count is zero; 38 signed-URL query values in status text are redacted placeholders.

## AI/ML readiness decision

No target is classified as **Ready for baseline model development**: no independent spatial/temporal model evaluation has been run, and record counts do not establish satellite predictability.

- **Conditionally suitable:** pH (method/source-specific), organic carbon (source/method-specific), SHC available N only, and method-specific EC. Requires metadata, duplicate grouping, target-specific filtering, and independent spatial/temporal evaluation.
- **Requires additional data:** available P/K, S, Zn, Fe, Cu, Mn, B, and other sparse fertility properties. Additional verified method-tagged labels and management context are needed.
- **Currently unsuitable:** satellite crop-disease risk, because no verified georeferenced field disease observations are integrated.

The 300-row pilot is not model training data approval. See [AGRIFUSION_ML_READINESS_REPORT.md](./AGRIFUSION_ML_READINESS_REPORT.md) for all target counts and conditions.

## Crop disease dataset assessment

There are zero verified georeferenced, dated, crop-specific, severity-labeled field disease observations in the repository/database. PlantVillage (54,306 images) and PlantDoc (2,598 images) are leaf-image classification/detection resources, not satellite-aligned ground truth; image reuse rights and per-image provenance require review. EPPO provides taxonomy/distribution context, not a ready field-event table. GBIF may contain pathogen/pest occurrences, but licensing, coordinate precision, event meaning, and verification vary; a specimen occurrence is not an infected-plot label or a negative control.

Do not derive disease labels from NDVI, NDMI, SAR, or thermal anomalies. The defensible next step is prospective, consented field collection with crop/variety, verified diagnosis, date precision, severity rubric, georeferenced plot and accuracy, phenology, management, observer/verification method, controls, and explicit data rights. Details and public source references are in [AGRIFUSION_CROP_DISEASE_DATASET_ASSESSMENT.md](./AGRIFUSION_CROP_DISEASE_DATASET_ASSESSMENT.md).

## Leakage-safe schema and training strategy

The 116-field pilot schema separates identity/provenance, spatial/time/depth metadata, source-specific soil outputs, Sentinel-1/2, Landsat, weather, terrain, modality masks, and quality/exclusion flags. Nulls remain null; availability masks distinguish missing from measured zero. Target columns are outputs only and must be excluded from input features. Village aggregates and SoilGrids predictions are not treated as point-level measured targets.

The future training protocol requires:

1. Freeze one source/method/unit/depth target definition and filter independently measured labels only.
2. Group repeated profiles, exact/near-duplicate locations, overlapping source IDs, and repeated acquisition footprints before splitting.
3. Use projected metric spatial blocks with buffers, a full independent geographic holdout, and temporal validation for reliably dated targets. Never use a random row split as fallback if a valid geographic split leaves insufficient data.
4. Enforce acquisition/weather cutoff at or before a valid sample date; exclude ambiguous dates from subannual matching.
5. Fit imputation, scaling, feature selection, and all learned preprocessing on training data only; preserve missingness and modality masks.
6. Publish deterministic split assignments, seed, source/config/code versions, and checksums; keep target measurements and direct target-derived information out of predictors.

Current approximate degree-grid grouping IDs are not equal-distance metric blocks and are provisional only. The full protocol is documented in [AGRIFUSION_DATA_SPLITTING_STRATEGY.md](./AGRIFUSION_DATA_SPLITTING_STRATEGY.md). The Parquet and provenance manifest are the validated pilot package; full-scale preprocessing is not started.

## Regression and operational checks

| Check | Result |
|---|---|
| Backend regression suite against current workspace code | **39/39 passed**, including temporal cutoff, SHC cycle mismatch, grouping, resume/redaction, satellite physics/scaling, WoSIS cleaning, and weather/terrain tests. |
| Frontend lint, TypeScript, Node 20 production build | **Passed**; two existing React-hook warnings were emitted. The Node 20 build is the verified result; a local Node 24 prerender attempt had an `Invalid URL` failure. |
| API live health / OpenAPI | HTTP 200 / 76 routes. |
| Frontend live response | HTTP 200; title `OpenFarm: Open Source Crop Intelligence Platform`. |
| Docker services | Database, Redis, processor, API, web, ML processor, tiler, and MinIO all reported healthy. |
| Database integrity / preservation | Existing migration state 0019; field/boundary and modality records were audited. No rows were changed and no volume was reset or deleted. |
| Pilot schema/checksum/temporal verification | 300 unique IDs, 116/116 schema fields, Zstandard compression, Parquet and schema checksums match manifest, zero future satellite acquisitions, zero unredacted credential-pattern hits. |

The field inventory contains duplicate `Field 11` names (0.9778 ha and 0.4406 ha); the former has modality records and the latter does not. This ambiguity should be resolved using stable field IDs rather than names. Existing integrations and API/frontend health were verified; this is not a claim that every external provider can serve every field/date on demand.

## Unresolved blockers and Phase 5 recommendations

1. Obtain SHC sampling depth, assay/extractant protocol, coordinate accuracy, and stable site/cycle identifiers; resolve the invalid coordinate and anomalous dates with source owners.
2. Keep SHC and WoSIS labels source/method-specific; do not pool total and available nutrients, P retention and available P, or differing pH/EC methods.
3. Determine whether SHC village aggregates overlap point survey lineage before any aggregate analysis.
4. Improve batching/cache efficiency and provider error handling before expanding the pilot; retain resumable checkpointing and budget/API-limit controls.
5. Build final distance-based spatial groups and geographic/temporal holdouts before any modeling. Assess target-specific eligible counts after coordinate, date, depth, method, duplicate, and feature-mask filtering.
6. Acquire independently verified, licensed crop-disease field observations before satellite disease-risk work.
7. Preserve per-row source provenance, weather-window dates, scene IDs, uncertainty, license, method, depth, and all extraction configuration in any future training release.

**Completion statement:** Phase 4 Step 6's code/data audit, pilot, deliverables, and available integration regression/operational checks are complete. This does not establish that satellite soil prediction works, does not certify training-ready labels, and does not start Phase 5 or model training.

## Deliverables

- [AGRIFUSION_DATASET_INVENTORY.json](./AGRIFUSION_DATASET_INVENTORY.json)
- [AGRIFUSION_ML_READINESS_REPORT.md](./AGRIFUSION_ML_READINESS_REPORT.md)
- [AGRIFUSION_FEATURE_SCHEMA.json](./AGRIFUSION_FEATURE_SCHEMA.json)
- [AGRIFUSION_DATA_DICTIONARY.md](./AGRIFUSION_DATA_DICTIONARY.md)
- [AGRIFUSION_DATA_SPLITTING_STRATEGY.md](./AGRIFUSION_DATA_SPLITTING_STRATEGY.md)
- [AGRIFUSION_CROP_DISEASE_DATASET_ASSESSMENT.md](./AGRIFUSION_CROP_DISEASE_DATASET_ASSESSMENT.md)
- [Validated Parquet pilot](./services/api/data/pilot/phase4_step6/agrifusion_phase4_pilot_v0.1.0.parquet)
- [Pilot provenance manifest](./services/api/data/pilot/phase4_step6/provenance_manifest.json)
