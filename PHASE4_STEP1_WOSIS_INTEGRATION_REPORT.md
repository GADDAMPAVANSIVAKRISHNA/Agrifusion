# Phase 4 — Step 1: ISRIC WoSIS India Dataset Integration Report

**Completion Date:** 2026-12-09  
**Project Scope:** Phase 4, Step 1 ONLY (ISRIC WoSIS India reference dataset audit, cleaning, standardization, PostGIS integration, reusable API/service layer, and verification). Model training and remaining Phase 4 steps (Soil Health Card, Sentinel-1, Landsat, custom ML) were intentionally NOT started.

---

## 1. Datasets Discovered

Exhaustive filesystem inspection across the workspace, user directories (`Documents`, `Downloads`, `Desktop`, `OneDrive`), `AGRIFUSION/PHASE_2_DATA/01_ISRIC_WoSIS` (empty directory), and QGIS project [`new agrifusion.qgz`](file:///C:/Users/Pavan/Desktop/new%20agrifusion.qgz) located **24 exported ISRIC WoSIS CSV files** (+ 24 `.qmd` QGIS metadata sidecars) in `C:\Users\Pavan\Documents\`:

| File | WoSIS Code | Raw Rows | Clean India Rows | Profiles | Unit | Property Group |
| :--- | :---: | ---: | ---: | ---: | :---: | :--- |
| `wosis_india_sites.csv` | `sites` | 142 | **142** | — | EPSG:4326 | Site locations |
| `wosis_india_profiles.csv` | `profiles` | 221 | **221** | 221 | — | Profile & taxonomy |
| `wosis_india_ph.csv` | `phaq` | 896 | **896** | 162 | `pH` | pH (H₂O) |
| `wosis_india_ph_cacl2.csv` | `phca` | 278 | **278** | 39 | `pH` | pH (CaCl₂) |
| `wosis_india_ph_kcl.csv` | `phkc` | 167,484 | **262** | 47 | `pH` | pH (KCl) |
| `wosis_india_orgc.csv` | `orgc` | 1,102 | **1,102** | 201 | `g/kg` | Organic Carbon |
| `wosis_india_nitrogen.csv` | `nitkjd` | 231 | **231** | 47 | `g/kg` | Total Nitrogen |
| `wosis_india_phosphorus_retention.csv` | `phprtn` | 62 | **62** | 7 | `%` | P-Retention Capacity |
| `wosis_india_calcium_carbonate.csv` | `tceq` | 670 | **670** | 136 | `g/kg` | CaCO₃ Equivalent |
| `wosis_india_cec.csv` | `cecph7` | 969 | **969** | 178 | `cmol(c)/kg` | CEC (buffered pH 7.0) |
| `wosis_india_ecec.csv` | `ecec` | 8 | **8** | 2 | `cmol(c)/kg` | Effective CEC |
| `wosis_india_ec_ratio_1_2.csv` | `elco20` | 137 | **137** | 19 | `dS/m` | EC (1:2 H₂O) |
| `wosis_india_ec_ratio_1_2_5.csv` | `elco25` | 311 | **311** | 64 | `dS/m` | EC (1:2.5 H₂O) |
| `wosis_india_ec_saturated_paste.csv` | `elcosp` | 296 | **296** | 59 | `dS/m` | EC (Saturated Paste) |
| `wosis_india_clay.csv` | `clay` | 894 | **894** | 161 | `%` | Texture (< 0.002 mm) |
| `wosis_india_silt.csv` | `silt` | 1,002 | **1,002** | 184 | `%` | Texture (0.002–0.05 mm) |
| `wosis_india_sand.csv` | `sand` | 1,002 | **1,002** | 184 | `%` | Texture (0.05–2 mm) |
| `WoSIS latest – Bulk density fine earth – oven dry.csv` | `bdfiod` | 304 | **304** | 56 | `kg/dm³` | Bulk Density (Fine Earth, Oven Dry) |
| `wosis_india_bulk_density_33kpa.csv` | `bdfi33` | 117 | **117** | 20 | `kg/dm³` | Bulk Density (Fine Earth, 33 kPa) |
| `wosis_india_bulk_density_whole_soil.csv` | `bdwsod` | 116 | **116** | 20 | `kg/dm³` | Bulk Density (Whole Soil, Oven Dry) |
| `wosis_india_water_retention_volumetric_33kpa.csv` | `wv0033` | 260 | **260** | 55 | `v/v %` | Volumetric Moisture (33 kPa) |
| `wosis_india_water_retention_volumetric_1500kpa.csv` | `wv1500` | 269 | **269** | 57 | `v/v %` | Volumetric Moisture (1500 kPa) |
| `wosis_india_water_retention_gravimetric_33kpa.csv` | `wg0033` | 117 | **117** | 20 | `w/w %` | Gravimetric Moisture (33 kPa) |
| `wosis_india_water_retention_gravimetric_1500kpa.csv` | `wg1500` | 153 | **153** | 20 | `w/w %` | Gravimetric Moisture (1500 kPa) |
| **Total Observations (22 Layers)** | — | **176,678** | **9,456** | **221** | — | **1,192 unique horizons** |

*(Note: Live WFS connection entries `bdfiad`, `bdfifm`, `phnf`, and `wv0010` also appeared in `new agrifusion.qgz` without country filters and had no local CSV exports.)*

---

## 2. Dataset Audit Findings & Data Quality Issues Identified

1. **Global Contamination in `wosis_india_ph_kcl.csv`:**
   - **167,222 of 167,484 rows** were non-India records (Belgium, USA, Brazil, Australia, Angola, etc., including `CC BY-NC 3.0` rows) caused by a QGIS WFS filter syntax typo (`"country_name" = 'India'%`).
   - Strict filtering (`country_name == 'India'` + India bounding box `lat 6°..38°N, lon 67°..98.5°E`) retained **262 verified India rows**.
2. **Same-Depth Horizon Intervals in `US-NCSS` (`14` cases):**
   - Several profiles contain two distinct sampled horizons sharing identical `(profile_id, upper_depth, lower_depth)` bounds (e.g., `profile_id=1052035`, `0–5 cm`: named horizon `layer_id=599987` `A` with `SOC=12.4 g/kg` vs unnamed companion `layer_id=599994` with `SOC=6.0 g/kg`).
   - Keying observations by `(wosis_layer_id, property_code)` preserves all distinct lab measurements without data loss.
3. **Phosphorus & Potassium Availability:**
   - **Potassium (`K`)** is completely absent from the collected WoSIS India layers.
   - **`wosis_india_phosphorus_retention.csv` (`phprtn`, 62 rows across 7 `US-NCSS` profiles)** measures **phosphate retention capacity (%)**, NOT plant-available/extractable phosphorus (Olsen-P / Bray-P). Both are kept strictly unfabricated (`NULL` where absent).
4. **Laboratory Method Heterogeneity:**
   - pH varies across H₂O (`1:1`, `1:2`, `1:2.5`), CaCl₂ (`1:2`, `1:2.5 1M`), and KCl (`1:1`, `1:2.5`).
   - Electrical conductivity varies across `1:2`, `1:2.5`, and `saturated paste` extracts.
   - Particle size (`clay`, `silt`, `sand`) includes **238 `no dispersion` pipette/sieve rows** alongside dispersed Calgon/standard runs. Texture closure (`sand + silt + clay`) spans `99.80%–100.20%` across `893` complete horizons (`0` violations).
   - Bulk density distinguishes oven-dry fine earth (`105–110°C`), reconstituted clod `33 kPa` (with replicate arrays in `value` parsed cleanly), and whole-soil oven-dry (`bdwsod`).
   - All methods are preserved separately in `wosis_observations.method_summary`, verbatim `method_options_raw`, and separate method columns in `wosis_ml_horizons`.
5. **Spatial Coverage, Positional Uncertainty & Temporal Span:**
   - **Sites:** `142` unique locations across India (`lat 8.4833°N – 32.0000°N`, `lon 69.8000°E – 94.0500°E`), `0` orphan profiles, `0` coordinate mismatches vs `sites`.
   - **Positional Uncertainty:**
     - `Circa 100 m`: **43 profiles** (`216` horizons) → `is_location_uncertain = False`, `ml_spatial_eligible = True`
     - `1 km - 10 km`: **15 profiles** → flagged `is_location_uncertain = True`, `ml_spatial_eligible = False`
     - `Over 10 km`: **163 profiles** → flagged `is_location_uncertain = True`, `ml_spatial_eligible = False`
   - **Sampling Years:** `1963 – 2014` (`218` profiles with year; `3` missing year; `109` missing month/day kept `NULL`).
6. **Datasets & Licenses Verified Open (India Records):**
   - `WD-WISE` (`6,028` obs — `CC BY 3.0`)
   - `US-NCSS` (`2,147` obs — `U.S. Public Domain 1.0`)
   - `WD-ISIS` (`474` obs — `CC BY 4.0`)
   - `WD-ISCN` (`409` obs — `U.S. Public Domain 1.0`)
   - `WD-Mangroves` (`390` obs — `CC0 1.0`)
   - `WD-NWAFU-SCS` (`8` obs — `U.S. Public Domain 1.0`)
   - Zero `CC BY-NC` rows remain in the cleaned Indian dataset.

---

## 3. Files Created or Modified

- **Cleaning & Standardization ETL:** [wosis_etl.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/wosis_etl.py)
- **Cleaned Datasets & Audit Manifest (`services/api/data/wosis_india/`):**
  - [wosis_india_sites_clean.csv](file:///c:/OpenFarm/OpenFarm/services/api/data/wosis_india/wosis_india_sites_clean.csv) (`142` rows)
  - [wosis_india_profiles_clean.csv](file:///c:/OpenFarm/OpenFarm/services/api/data/wosis_india/wosis_india_profiles_clean.csv) (`221` rows)
  - [wosis_india_observations_clean.csv](file:///c:/OpenFarm/OpenFarm/services/api/data/wosis_india/wosis_india_observations_clean.csv) (`9,456` rows)
  - [wosis_india_ml_horizons.csv](file:///c:/OpenFarm/OpenFarm/services/api/data/wosis_india/wosis_india_ml_horizons.csv) (`1,192` rows)
  - [wosis_india_audit_manifest.json](file:///c:/OpenFarm/OpenFarm/services/api/data/wosis_india/wosis_india_audit_manifest.json)
- **ORM Models & Alembic Migration:**
  - [tables.py](file:///c:/OpenFarm/OpenFarm/services/api/app/models/tables.py) — added `WosisSite`, `WosisProfile`, `WosisObservation`, `WosisMlHorizon`
  - [0015_add_wosis_india_tables.py](file:///c:/OpenFarm/OpenFarm/services/api/alembic/versions/0015_add_wosis_india_tables.py) — PostGIS tables & GIST spatial indexes (`alembic_version = 0015`)
- **Reusable Data-Access Service, Schemas & FastAPI Router:**
  - [wosis_service.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/wosis_service.py) — idempotent `ingest_wosis_india()` upsert loader + `get_wosis_summary_stats()` + `find_nearby_wosis_profiles()`
  - [wosis.py schema](file:///c:/OpenFarm/OpenFarm/services/api/app/schemas/wosis.py)
  - [wosis.py router](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/wosis.py) & wired in [main.py](file:///c:/OpenFarm/OpenFarm/services/api/app/main.py)
- **Unit & Data-Integrity Tests:** [test_wosis_integration.py](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_wosis_integration.py)

---

## 4. Database & API Integration Details

### Isolated Database Schema
All WoSIS ground-truth data resides in 4 dedicated PostGIS tables separate from `soil_profiles` / `soil_layers` / `soil_field_summary`:
- `wosis_sites` (`142` rows, GIST point index)
- `wosis_profiles` (`221` rows, taxonomy WRB/FAO/USDA, uncertainty flags, GIST point index)
- `wosis_observations` (`9,456` rows, keyed cleanly by `UNIQUE (wosis_layer_id, property_code)`, storing raw replicate arrays + laboratory `method_summary` + `method_options_raw`)
- `wosis_ml_horizons` (`1,192` wide horizon rows, `216` with `ml_spatial_eligible = True`, missing properties strictly `NULL`)

### API Endpoints Added (`/v1`)
1. `GET /v1/wosis/summary` — dataset counts, bounding box, temporal span, property statistics, uncertainty breakdown, and missing P/K disclosures.
2. `GET /v1/wosis/profiles` — paginated profile search with `dataset_code`, `spatial_eligible_only`, and `min_year` filters.
3. `GET /v1/wosis/profiles/{wosis_profile_id}` — complete laboratory observations ordered by depth with analytical methods and replicate counts.
4. `GET /v1/wosis/ml-horizons` — paginated, null-preserving AI/ML horizon matrix with `spatial_eligible_only`, `require_soc`, `require_ph`, `require_nitrogen`, `require_texture`, and `max_upper_depth_cm` filters.
5. `GET /v1/fields/{field_id}/soil/wosis-nearby` — PostGIS `Geography` spherical proximity search around a farm field returning distance (`km`), positional uncertainty flag, and an explicit regional disclaimer (`separation_notice`). Never alters `soil_profiles` (`soilgrids`).

---

## 5. Verification & Test Results

- **Container & Migration Status:** `api` and `processor` rebuilt cleanly; `alembic_version = 0015`; all 8 compose services running healthy (`/healthz` -> `200 OK`).
- **Idempotent Ingestion Check:** Running `docker exec openfarm-api-1 python -m app.core.wosis_service` twice in sequence yielded identical counts both times (`sites=142`, `profiles=221`, `observations=9456`, `ml_horizons=1192`), `0` duplicate records.
- **Unit & Regression Test Suite (`docker exec openfarm-api-1 python -m unittest discover -s tests -v`):** **`14/14` PASSED** (`0.028s`) — 9 Phase 3 scientific tests + 5 new Phase 4 WoSIS ETL/integrity tests.
- **Live DB & Authenticated Endpoint Checks:**
  - `GET /v1/wosis/summary` -> `HTTP 200` (`142` sites, `221` profiles, `9,456` observations, `1,192` ML horizons, `216` spatially eligible horizons, `22` property classes)
  - `GET /v1/wosis/profiles?spatial_eligible_only=true&limit=3` -> `HTTP 200` (`is_location_uncertain=False`)
  - `GET /v1/wosis/profiles/1052034` -> `HTTP 200` (`83` observations with method metadata)
  - `GET /v1/wosis/ml-horizons?spatial_eligible_only=true&require_soc=true&limit=2` -> `HTTP 200` (`173` matching horizons; `nitrogen_g_kg: null` verified, and `961/1,192` horizons preserve `NULL` nitrogen)
  - `GET /v1/fields/a59c6675-47e0-4c0d-8e6f-a9227a7b2564/soil/wosis-nearby?radius_km=250&limit=3` (`Field 43`) -> `HTTP 200` (`count=3`, nearest profile `173.27 km` away, `is_location_uncertain=True`, explicit regional separation notice)
  - Existing Field 43 SoilGrids endpoints intact: `/soil` (`200`, `source='soilgrids'`, `6` layers) and `/soil/summary` (`200`, `avg_ph=7.31`, `total_soc_stock_t_ha=181.73`).

---

## 6. Remaining Limitations & AI/ML Readiness

### Limitations
1. **Sparse Spatial Density Near Tirupati / Andhra Pradesh:** Only `142` WoSIS India sites exist across all of India in this export; the closest site to `AgriFusion Test Farm` (`Field 43`) is `~173.3 km` away (`186.4 km` from Tirupati town). WoSIS cannot replace dense local soil testing.
2. **Legacy Temporal Dates & Location Uncertainty:** Most profiles date from `1963–2014` (`6` legacy datasets), and **178 of 221 profiles (`80.5%`)** carry `1 km - 10 km` or `Over 10 km` positional uncertainty.
3. **Missing Primary Macronutrients:** Extractable `P` and `K` are missing and must come from **Phase 4 — Step 2 (India Soil Health Card / SLUSI integration)**.

### AI/ML Training Readiness
The `wosis_ml_horizons` table & `wosis_india_ml_horizons.csv` export are structured cleanly for future multi-task / masked-loss soil ML training:
- Every horizon carries `ml_spatial_eligible` so `10m–30m` Sentinel-2/Landsat covariate extraction can strictly filter to the **`216` horizons (`43` profiles) at `Circa 100 m` accuracy**, or include uncertain profiles strictly with coarse covariates/downweighting.
- Separate method columns (`ph_h2o`, `ph_cacl2`, `ph_kcl`; `ec_1_2`, `ec_1_2_5`, `ec_sat_paste`; `texture_method` noting `no dispersion`) prevent cross-method label leakage.
- Unmeasured targets stay strictly `NULL` alongside explicit availability masks (`has_ph`, `has_soc`, `has_nitrogen`, `has_texture`, `has_water_retention`), supporting masked loss training without zero-imputation bias.
