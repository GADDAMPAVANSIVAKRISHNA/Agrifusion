# AgriFusion Phase 5 — Step 3: Large-Scale Satellite & Environmental Feature Extraction Report

**Completion Date:** 2026-12-10  
**Pipeline Version:** `1.0.0` (`services/api/app/core/batch_extractor.py`)  
**Execution Scope:** Nested staged extraction **Stage A (`1,000`) -> Stage B (`5,000`) -> Stage C (`10,000`)** over strictly non-conflicting SHC training candidates (`2023-04-15` to `2024-09-26`), covering **30 Indian states/UTs** and **1,156 EPSG:7755 50 km conformal metric blocks**.

---

## 1. Executive Summary

All three planned extraction stages (**1,000**, **5,000**, and **10,000** records) completed end-to-end with zero pipeline crashes, zero API extraction failures, zero temporal leakage violations, and zero predictor allowlist leaks:

- **Stage C (`10,000` records) Final Yield:** **`9,713 / 10,000` (`97.13%`) complete across all 5 modalities**, `287` (`2.87%`) partial due strictly to physical pre-sampling cloud/orbit gaps, **`0` failed all modalities**.
- **Modality Coverage at 10,000 Scale:** Sentinel-1 SAR `99.03%`, Sentinel-2 10-band Optical `98.79%`, Landsat 8/9 C2 L2 + LST `98.95%`, ERA5-Land 7/14/30/60/90d Weather `100.00%`, Copernicus DEM + MERIT Hydro Terrain `100.00%`.
- **Leakage & Scientific Safeguards Verified:** Programmatic audit (`AGRIFUSION_TEMPORAL_LEAKAGE_AUDIT.json`) confirmed **`0` future Sentinel-1 / Sentinel-2 / Landsat / Weather / Sequence observations** and **`0` denied soil co-measurement overlaps** across all three stages.
- **OpenFarm Preserved Intact:** PostgreSQL retains `5,181,660` SHC records, `9,456` WoSIS India observations, and all Field 43 (`255` raster layers, `13` SAR, `14` Landsat, `1` terrain, `1` soil summary) and Field 11 (`71` raster layers, `8` SAR, `14` Landsat, `1` terrain, `1` soil summary) records untouched.
- **Zero ML Model Training Started:** Targets remain classified as `"Conditionally suitable"` / `"Requires additional data"` / `"Currently unsuitable"` in [AGRIFUSION_TARGET_READINESS_MATRIX.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_READINESS_MATRIX.json) until Phase 5 Step 4 spatial/temporal baseline evaluations.

---

## 2. Candidate Manifest Validation & CRS Correction

- **Strict Manifest Nesting Verified:** Set intersections confirmed `manifest_1000 ⊂ manifest_5000 ⊂ manifest_10000` (`|1k ∩ 5k| = 1,000`, `|5k ∩ 10k| = 5,000`, `10,000` distinct `location_group_id` values, zero duplicates, zero future dates, zero quarantined Rohtak `67.577°E` anomalies).
- **`EPSG:7755` Definition Corrected:** Verified via `pyproj.CRS.from_epsg(7755)` that `WGS 84 / India NSF LCC` is a **conformal** (`Lambert Conic Conformal 2SP`) projected metric CRS (metres), *not* strictly equal-area. Corrected misleading docstrings/descriptions in [soil_standardization.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_standardization.py) and [soil_candidate_builder.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_candidate_builder.py).

---

## 3. Extracted Modalities, Physics & Validation

| Modality | Source & License | Features Extracted | Preprocessing & Quality Safeguards |
| :--- | :--- | :--- | :--- |
| **Sentinel-1 SAR** | GEE `COPERNICUS/S1_GRD_FLOAT` (Copernicus open license) | `VV_dB`, `VH_dB`, `VV/VH`, `VH/VV` linear, dual-pol `RVI = 4·VH/(VV+VH)`, same-orbit `ΔVV`, `ΔVH`, 45d `std`, 45d sequence | Extracted in linear power $\sigma^0$; locked strictly to the latest `orbitProperties_pass` + `relativeOrbitNumber_start` before dB/delta conversion. |
| **Sentinel-2 Optical** | GEE `COPERNICUS/S2_SR_HARMONIZED` (Copernicus open license) | 10 bands (`B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12`), `NDVI, EVI, SAVI, NDWI, NDMI, BSI, NDRE1, NDRE2, CI_rededge`, 45d stats & sequence | Resolves Step 1/2 missing SWIR & Red-Edge point gap; masked `SCL ∉ {0,1,3,8,9,10}` (`>25%` clear pixels over `20m` buffer); harmonized `-1000` PB04.00 shift not double-applied. |
| **Landsat 8 & 9 C2 L2** | GEE `LC08/C02/T1_L2` + `LC09/C02/T1_L2` (USGS Public Domain) | 6 SR bands (`Blue..SWIR2`), `NDVI, EVI, SAVI, NDWI, NDMI, BSI`, `ST_B10` LST (`°C`), `ST_QA` (`K`), 60d sequence | USGS C2 scale/offset (`0.0000275*DN - 0.2`, `0.00341802*DN + 149 - 273.15`), `QA_PIXEL & 63 == 0` & `QA_RADSAT == 0`; documents `~100m` native thermal resolution & `10/9,885` warm-season `ST_B10 < 0°C` cold-edge outliers. |
| **Historical Weather** | GEE `ECMWF/ERA5_LAND/DAILY_AGGR` (`0.1°`, Copernicus C3S) validated vs `open_meteo_era5_land_archive` | 7/14/30/60/90d temp, precip, FAO-56 ET0, water balance, VPD, RH, solar rad, wind, GDD, heat stress `>35°C`, soil temp & moisture (`0-7`, `7-28`, `28-100 cm`) + 20 provenance columns | Strictly pre-reference (`obs_date <= sample_date`, `0` forecasts); Open-Meteo `843`-sample cross-check (`r = 0.990` temp, `r = 0.994` GDD, `r = 0.985` VPD, `r = 0.941` soil moisture). |
| **Terrain** | GEE `COPERNICUS/DEM/GLO30_2024_1` (`30m`) + `MERIT/Hydro/v1_0_1` | Elevation, Horn slope & aspect, northness, eastness, TRI, TPI (`150m`), profile curvature proxy, TWI proxy, landform class | Applied explicit `.setDefaultProjection(dem_col.first().projection())` after detecting `mosaic()` default projection masking `slope`/`aspect` during 15-point smoke validation. |

---

## 4. Stage Results & Generated Datasets

All versioned Zstandard Parquets, sequence Parquets, stage audits, failure manifests, and SHA-256 checksums reside under `services/api/data/features/`:

| Deliverable Path | Rows / Metrics | SHA-256 Prefix |
| :--- | :--- | :--- |
| [agrifusion_features_1000_v1.0.0.parquet](file:///c:/OpenFarm/OpenFarm/services/api/data/features/stage_1000_v1.0.0/agrifusion_features_1000_v1.0.0.parquet) (`708,835` B) + [sequences](file:///c:/OpenFarm/OpenFarm/services/api/data/features/stage_1000_v1.0.0/agrifusion_sequences_1000_v1.0.0.parquet) | `1,000` rows × `164` cols; `971` complete (`97.10%`), `29` partial, `0` failed, `0` leaks | `db924486cb935df4...` |
| [agrifusion_features_5000_v1.0.0.parquet](file:///c:/OpenFarm/OpenFarm/services/api/data/features/stage_5000_v1.0.0/agrifusion_features_5000_v1.0.0.parquet) (`2,577,602` B) + [sequences](file:///c:/OpenFarm/OpenFarm/services/api/data/features/stage_5000_v1.0.0/agrifusion_sequences_5000_v1.0.0.parquet) | `5,000` rows × `164` cols; `4,854` complete (`97.08%`), `146` partial, `0` failed, `0` leaks | `f770b15be205d978...` |
| [agrifusion_features_10000_v1.0.0.parquet](file:///c:/OpenFarm/OpenFarm/services/api/data/features/stage_10000_v1.0.0/agrifusion_features_10000_v1.0.0.parquet) (`4,537,156` B) + [sequences](file:///c:/OpenFarm/OpenFarm/services/api/data/features/stage_10000_v1.0.0/agrifusion_sequences_10000_v1.0.0.parquet) | `10,000` rows × `164` cols; `9,713` complete (`97.13%`), `287` partial, `0` failed, `0` leaks | `dcd5e50ecf108b11...` |

### Target-Specific Valid Sample Counts in Stage C (`10,000`)
- **`ph_clean`**: `10,000` (`min 2.50`, `median 7.24`, `max 9.85`)
- **`oc_pct_clean` / `soc_g_kg_standardized`**: `10,000` (`median 0.50%`)
- **`ec_ds_m_clean`**: `9,985` (`median 0.30 dS/m`)
- **`avail_p_kg_ha_clean`**: `9,919` *(assesses additional-data readiness)*
- **`avail_k_kg_ha_clean`**: `9,924` *(assesses additional-data readiness)*
- **`avail_n_kg_ha_clean`**: `8,422` (`median 222.0 kg/ha`)

---

## 5. Verification, Docker Health & Frontend Checks

- **Backend Unit Suite (`openfarm-api-1`):** `python -m unittest discover -s tests -v` -> **`54/54` tests passed in `0.348s`** (including 5 new Step 3 tests in [test_phase5_step3_batch_extraction.py](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_phase5_step3_batch_extraction.py) covering S2 10-band indices, S1 linear->dB/RVI/delta, Landsat bounds, SQLite WAL round-trip, and future-sequence/allowlist leak detection).
- **Docker Health (`docker compose ps`):** All **8/8** services (`api`, `db`, `minio`, `ml-processor`, `processor`, `redis`, `tiler`, `web`) `running (healthy)` after rebuilding `api` and `processor`.
- **Live HTTP & PostgreSQL Integrity:** HTTP `200` on `/en` (`:3000`), `/docs` (`:8000`), `/healthz` (`:8080`), and `/minio/health/live` (`:9000`); DB preserves `5,181,660` SHC samples, `9,456` WoSIS observations, Field 43 (`255` S2, `13` S1, `14` LS), and Field 11 (`71` S2, `8` S1, `14` LS).
- **Frontend Lint & Type-Check:** `next lint` (`No ESLint warnings or errors`) and `tsc --noEmit` both exited `0`. Host `next build` failed cleanly with Windows `EPERM: mkdir c:\OpenFarm\OpenFarm\apps\web\.next\...` due to live `openfarm-web-1` `next dev` directory locks (no frontend files were modified during Step 3).

---

## 6. Remaining Limitations & Recommendations for Phase 5 — Step 4

1. **Satellite Crop Disease Remains Blocked:** Zero georeferenced dated field crop-disease ground-truth records exist; do not synthesize disease labels from NDVI/NDMI/LST.
2. **SHC Assay & Depth Heterogeneity:** Unrecorded per-row laboratory extractants/reagents (Olsen vs Bray P, Water vs CaCl2 pH) and nominal `0-15 cm` depth remain intrinsic SHC limitations requiring spatial-block holdout evaluation (`EPSG:7755` `50 km` blocks) and residual error analysis in Step 4.
3. **Landsat Thermal Cold Outliers (`10 / 9,885` warm-season rows):** Apply training-fold-only consistency filtering (`|ls_lst_c_mean - wx_30d_temp_mean_c| <= 25°C`) before using `ls_lst_c_mean` in tabular/DL models.
4. **Files Created & Modified Index:**
   - Core/Code: [batch_extractor.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/batch_extractor.py), [soil_standardization.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_standardization.py), [soil_candidate_builder.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_candidate_builder.py), [test_phase5_step3_batch_extraction.py](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_phase5_step3_batch_extraction.py)
   - Reports/Configs: [PHASE_5_STEP_3_FEATURE_EXTRACTION_REPORT.md](file:///c:/OpenFarm/OpenFarm/PHASE_5_STEP_3_FEATURE_EXTRACTION_REPORT.md), [AGRIFUSION_BATCH_EXTRACTION_ARCHITECTURE.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_BATCH_EXTRACTION_ARCHITECTURE.md), [AGRIFUSION_EXTRACTION_CONFIG.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_EXTRACTION_CONFIG.json), [AGRIFUSION_FEATURE_COVERAGE_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_FEATURE_COVERAGE_REPORT.md), [AGRIFUSION_TEMPORAL_LEAKAGE_AUDIT.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TEMPORAL_LEAKAGE_AUDIT.json), [AGRIFUSION_EXTRACTION_PERFORMANCE_REPORT.md](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_EXTRACTION_PERFORMANCE_REPORT.md), [AGRIFUSION_TARGET_READINESS_MATRIX.json](file:///c:/OpenFarm/OpenFarm/AGRIFUSION_TARGET_READINESS_MATRIX.json)
   - Stage Artifacts & Caches: `services/api/data/features/stage_{1000,5000,10000}_v1.0.0/` (`agrifusion_features_*.parquet`, `agrifusion_sequences_*.parquet`, `stage_audit.json`, `failures_manifest.json`, `provenance_manifest.json`, `checksums_sha256.json`) and `services/api/data/feature_cache/`.
