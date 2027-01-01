# AgriFusion Phase 5 Step 3: Batch Feature Extraction Architecture

**Document Status:** Phase 5 — Step 3 Production Extraction Architecture  
**Version:** `1.0.0` (`services/api/app/core/batch_extractor.py`)  
**Scope:** Nested staged multimodal feature extraction (`1,000 -> 5,000 -> 10,000`) over cleaned Soil Health Card (`SHC`) training candidates; historical ISRIC WoSIS records remain strictly segregated from modern satellite alignment.

---

## 1. End-to-End Architecture Overview

Large-scale extraction is decoupled into **three idempotent, checkpointed stages** backed by persistent SQLite WAL key-value caches before Parquet assembly:

```
Cleaned Step 2 Candidate Manifests (Strictly Nested: 1,000 ⊂ 5,000 ⊂ 10,000)
   ├── 1. Host GEE Satellite + DEM Engine (ee.FeatureCollection.map server-side reduction)
   │      ├── COPERNICUS/S1_GRD_FLOAT (sigma0 linear power, dominant orbit, 45d sequence)
   │      ├── COPERNICUS/S2_SR_HARMONIZED (10 bands B2–B12, SCL mask, 9 indices, 45d sequence)
   │      ├── LANDSAT/LC08 + LC09 C02/T1_L2 (6 SR bands + ST_B10 LST + ST_QA, 60d sequence)
   │      └── COPERNICUS/DEM/GLO30_2024_1 (setDefaultProjection + ee.Terrain) + MERIT/Hydro TWI
   │             └──► Persistent SQLite Cache: agrifusion_features_cache.sqlite (ns='gee_sat_dem')
   │
   ├── 2. Historical Weather Engine (0.1° ~11.1 km Grid-Deduplicated Daily Archive)
   │      ├── Container Open-Meteo Validation Tier (api_weather_extractor.py -> 843 Stage A cells)
   │      └── Scalable GEE ECMWF/ERA5_LAND/DAILY_AGGR + FAO-56 Penman-Monteith ET0 Tier
   │             └──► Persistent SQLite Cache: agrifusion_era5_cache.sqlite (ns='gee_era5_grid')
   │             └──► Reuses app.core.weather_features.compute_multi_window_features (7,14,30,60,90d)
   │
   └── 3. Parquet Assembler, Target Leakage Guard & Audit Gate
          ├── Joins candidate labels + cached GEE Sat/DEM + Weather features on `sample_uid`
          ├── Enforces `obs_date <= sample_date` on latest acquisitions & every temporal sequence item
          ├── Verifies zero predictor-denylist overlap (`feature_allowlist.py`)
          └── Outputs Zstd Parquet (tabular + compact DL sequences) + manifests + SHA-256 checksums
```

---

## 2. Core Implementation Modules & Responsibilities

| Module | Location | Responsibility |
| :--- | :--- | :--- |
| **Core Extraction Library** | `services/api/app/core/batch_extractor.py` | Immutable `ExtractionConfig`, validated S1 linear-power-to-dB physics, S2 10-band + red-edge indices, Landsat C2 L2 reflectance/thermal clamping, `SqliteFeatureCache` (`WAL` mode), and `audit_extracted_feature_rows()`. |
| **Allowlist & Leakage Guard** | `services/api/app/core/feature_allowlist.py` | Target-specific predictor allowlists/denylists preventing target co-measurement or fertility-rating leakage. |
| **Weather Feature Engine** | `services/api/app/core/weather_features.py` | Pure historical `compute_multi_window_features` across `(7, 14, 30, 60, 90)` day lookbacks, computing VPD, GDD (`Tbase = 10°C`), ET0, water balance, soil depth moisture/temperature, and 20 temporal provenance fields. |
| **CRS & Soil Candidate Builder** | `services/api/app/core/soil_standardization.py`, `soil_candidate_builder.py` | Canonical India SHC Parquet shards and strictly nested `1,000 / 5,000 / 10,000` candidate manifests blocked under `EPSG:7755` (`WGS 84 / India NSF LCC` **conformal** 2SP metric CRS — explicitly *not* equal-area). |
| **Unit Verification Suite** | `services/api/tests/test_phase5_step3_batch_extraction.py` | Automated tests covering S2 scaling/indices, S1 linear/dB/RVI/delta-VV physics, Landsat LST bounds, SQLite WAL persistence, and temporal/predictor leakage detection. |

---

## 3. Provider Selection, Quota Management & Scaling Rationale

### 3.1 Satellite & Terrain (`agrifusion-513805` on Google Earth Engine)
- **Server-Side Reduction:** Extracting `15` locations × `4` datasets per single `ee.FeatureCollection.map()` RPC eliminates per-sample GeoTIFF downloads (~`0.5–0.65s` amortized latency per sample across 4 workers) and prevents WSL2/Docker AWS `/vsicurl/` DNS failures encountered with concurrent `copernicus-dem-30m.s3.amazonaws.com` requests.
- **COPERNICUS/DEM/GLO30_2024_1 Projection Fix:** Because `ImageCollection.mosaic()` reverts to default WGS84 `1°` metadata in GEE, `.setDefaultProjection(dem_col.first().projection())` is explicitly applied prior to `ee.Terrain.products()`, ensuring valid Horn `slope_deg`, `aspect_deg`, `northness`, `eastness`, MERIT-Hydro `twi_mean`, and `ter_landform_class`.
- **Retry & Chunking:** Transient GEE HTTP/SSL errors trigger exponential backoff (`2.5s * 2^attempt`); persistent batch failures automatically bisect to size-3 sub-chunks so one failing point never drops a batch.

### 3.2 Historical Weather Scaling Decision (`Open-Meteo` Quota vs `GEE ERA5-Land`)
- **Empirical Quota Observation:** Open-Meteo's free Archive endpoint enforces a **5,000 weighted calls/hour** and **10,000 weighted calls/day** limit. Extracting `9` daily + `6` hourly soil-depth variables over `90` days consumes ~`6` weighted call units per `0.1°` cell, terminating unthrottled Stage A extraction cleanly via `QuotaExceededError` after `821` API calls (`843/1,000` samples cached with `0` empty errors). Extrapolating to Stage B (`4,060` unique cells) and Stage C (`6,810` unique cells) requires ~`24,360`–`40,860` Open-Meteo weighted calls, exceeding single-day free-tier quotas.
- **Harmonized Solution:** To avoid mixing two weather providers inside training stages and to stay within free academic quotas, weather extraction uses **`ECMWF/ERA5_LAND/DAILY_AGGR`** (`0.1°` / ~11.1 km native ERA5-Land daily aggregates — the same underlying ECMWF reanalysis behind Open-Meteo Archive) batched over GEE `0.1°` grid cells (`25km` coastal-island fallback for Andaman & coastal pixels where ERA5-Land masks ocean), computing **FAO-56 Penman-Monteith ET0** directly from ERA5-Land net solar/thermal radiation, 10m wind, surface pressure, $T_{\max}$, $T_{\min}$, and dewpoint $T_d$.
- **Cross-Source Scientific Validation:** Retained `843` Open-Meteo Stage A samples were quantitatively cross-checked against GEE ERA5-Land + FAO-56 (`r = 0.990` for 30d mean temperature, `r = 0.994` for 90d GDD, `r = 0.985` for 30d VPD, `r = 0.941` for 0–7 cm soil moisture).

---

## 4. Spatial, Temporal, and Cache Policies

| Parameter | Policy | Scientific Rationale |
| :--- | :--- | :--- |
| **Sentinel-1 Window & Orbit** | `45` days (`<= sample_date`), `20m` buffer, **dominant pass + relative orbit lock** | Prevents ascending/descending backscatter geometry shifts from corrupting temporal deltas (`ΔVV`, `ΔVH`) and variance. |
| **Sentinel-2 Window & Mask** | `45` days (`<= sample_date`), `20m` buffer, `SCL ∉ {0,1,3,8,9,10}`, `>25%` clear pixels | Harmonized SR already applies post-Jan-2022 `-1000` offset; scales linearly by `0.0001`. |
| **Landsat 8/9 Window & Mask** | `60` days (`<= sample_date`), `30m` buffer, `QA_PIXEL & 63 == 0` and `QA_RADSAT == 0`, `>25%` clear | Preserves C2 L2 `0.0000275*DN - 0.2` optical reflectance and `0.00341802*DN + 149.0 - 273.15` (`~100m` native thermal) warning metadata. |
| **Historical Weather Windows** | `7, 14, 30, 60, 90` days (`<= sample_date`), `0.1°` cell key `round(lat,1)|round(lon,1)` | Strictly pre-reference; zero forecast records (`is_forecast = False`). |
| **Terrain Context** | Static `COPERNICUS/DEM/GLO30_2024_1` (`30m`) + `MERIT/Hydro` over `45m` plot buffer / `150m` TPI | Cached identically across dates for repeated plot revisits. |
| **Nested Cache Reuse** | Keyed by `sample_uid|sample_date` (GEE Sat/DEM) and `lat_r|lon_r` spanning `[min_d-89, max_d]` (ERA5) | Guarantees `1,000 ⊂ 5,000 ⊂ 10,000` nesting incurs zero duplicate extraction of previously processed samples. |
