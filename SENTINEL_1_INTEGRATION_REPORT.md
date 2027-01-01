# AgriFusion — Phase 4, Step 3: Sentinel-1 Satellite Data Integration Report

**Date:** 2026-12-10  
**Project:** AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture (OpenFarm codebase)  
**Scope Completed:** Phase 4 — Step 3 (`Sentinel-1 SAR Data Integration`)  
**Existing State Preserved:** Database volumes, user/auth sessions, AgriFusion Test Farm (24 fields), Phase 3 scientific fixes, WoSIS India (`142` sites / `221` profiles / `9,456` observations / `1,192` ML horizons), and India Soil Health Card (`5,181,660` SLUSI GPS records / `374,146` village-year rows / `2,861` district summaries). No AI/ML model training or Landsat integration was started.

---

## 1. Selected Data Source, Provider Evaluation, and Licensing

Four legally accessible Sentinel-1 archives were evaluated against `AgriFusion Test Farm` (Field 43, Andhra Pradesh, India):

| Provider / Collection | Access & Credentials | Calibration / Product | Spatial Coverage over Field 43 | Runtime Decision |
|---|---|---|---|---|
| **Microsoft Planetary Computer `sentinel-1-rtc`** (`CC-BY-4.0`) | Free anonymous STAC + SAS token signing (`planetarycomputer.microsoft.com/api/stac/v1`), works cleanly inside Docker without OAuth secrets | Radiometrically Terrain-Corrected (`gamma0`), **10 m** `float32` COG in linear power, orbit-corrected (`RESORB`), thermal/border noise removed | **63 scenes** verified (`2024-12-06` to `2026-12-03`); **13 scenes** in `2026-07-01..2026-12-10` | **Selected primary runtime source** |
| **Google Earth Engine `COPERNICUS/S1_GRD`** (`Copernicus Sentinel Data`) | Project `agrifusion-513805` authenticated on host (`~/.config/earthengine/credentials`) | `sigma0` in dB (S1TBX orbit + border/thermal noise + SRTM30 terrain correction, non-RTC) | **8 scenes** verified (`2026-09-01..2026-12-10`); latest `2026-12-03` (`DESCENDING #92`, `angle = 41.3782°`, `VV = -10.41 dB`, `VH = -17.44 dB`) | Secondary cross-validation / future GEE point export (`PROVIDER_PREPROCESSING_SPECS["gee_s1_grd"]` supported) |
| **Alaska Satellite Facility (`api.daac.asf.alaska.edu`)** | Search public; GRD downloads require Earthdata login + on-demand RTC billing/wait | Raw L1 GRD or asynchronous On-Demand RTC | 3 raw hits checked | Not selected for interactive Docker field ingestion |
| **Element84 Earth Search (`sentinel-1-grd`) / CDSE STAC** | Search public; Element84 S3 bucket requester-pays, CDSE raw L1 GRD lacks server-side RTC without auth + SNAP pipeline | Raw L1 GRD | Searchable; uncalibrated raw L1 | Not selected (`cop-dem-glo-30` HTTPS COG used for DEM terrain) |

**License:** Microsoft Planetary Computer `sentinel-1-rtc` is derived from Copernicus Sentinel-1 data (free, full, and open) and redistributed as analysis-ready COGs under **CC-BY-4.0** attribution (`Planetary Computer / Copernicus Sentinel-1`).

---

## 2. Architecture and Implementation Details

The Sentinel-1 integration follows OpenFarm's existing geospatial stack without altering Sentinel-2's `INDEX_REGISTRY` or mixing optical and radar schemas:

1. **Database (`PostgreSQL/PostGIS`)**:
   - Added `SarObservation` (`sar_observations` table) via Alembic revision `0017`, storing orbit identity (`orbit_state`, `relative_orbit`, `absolute_orbit`), platform/mode (`sentinel-1d` / `IW`), linear & dB statistics (`vv_linear_mean`, `vh_linear_mean`, `vv_db_mean`, `vv_db_median`, `vv_db_stddev`, `vh_db_mean`, `vh_db_median`, `vh_db_stddev`), linear ratios (`vv_vh_ratio_linear`, `vh_vv_ratio_linear`), dual-pol RVI distribution (`rvi_mean`, `rvi_median`, `rvi_p10`, `rvi_p90`, `rvi_stddev`), same-orbit temporal deltas (`delta_vv_db`, `delta_vh_db`, `delta_rvi`), uncalibrated proxy labels (`radar_vegetation_proxy`, `radar_moisture_proxy`), MinIO/Silo COG URIs (`vv_cog_uri`, `vh_cog_uri`, `rvi_cog_uri`), and full provider provenance (`provenance_json`).
   - Enforced uniqueness via `uq_sar_field_date_orbit` (`field_id`, `acquisition_date`, `orbit_state`, `relative_orbit`) for strict PostgreSQL `ON CONFLICT DO UPDATE` idempotency.
2. **Processing Core (`app/core/sar_processing.py`)**:
   - Provider-aware normalization (`normalize_to_linear_power`), pure-NumPy NaN-aware `3x3` Lee speckle filter in linear power, dual-polarization RVI, and conservative proxy classification.
   - Dedicated `SAR_DISPLAY_CONFIG` for TiTiler rendering (`VV`: `gray` `[-22, -2] dB`, `VH`: `gray` `[-28, -8] dB`, `RVI`: `ylgn` `[0.0, 1.2]`), wired into `routers/monitoring.py` and `routers/share.py`.
3. **Celery Pipeline (`app/tasks/sar.py`, registered in `app/worker.py`)**:
   - Searches Planetary Computer STAC intersecting field geometry, deduplicates same-date slices cleanly, signs COG URLs with a cached (~20 min) anonymous SAS token, warps `vv`/`vh` windows directly to the field's target UTM 10 m grid (`compute_target_grid`), clips strictly to field geometry, computes SAR features, writes 3 COGs (`vv.tif`, `vh.tif`, `rvi.tif`) to Silo object storage, upserts `SarObservation`, `RasterLayer`, and `FieldStat`, and recomputes `_recompute_same_orbit_deltas` partitioned strictly by `(orbit_state, relative_orbit)`.
4. **Multimodal Feature Extractor (`app/core/multimodal_features.py`)**:
   - Combines field-level or point-level Sentinel-1 SAR (dominant-orbit filtered), Sentinel-2 (`NDVI`, `EVI`, `SAVI`, `NDWI`, `NDMI`), soil (`WoSIS` + `SHC` + `SoilGrids`, kept strictly separated), 30-day weather (`temp`, `precip`, `ET0`, `water_balance`), and Copernicus DEM GLO-30 (`elevation_m`, `slope_deg` over HTTPS `copernicus-dem-30m.s3.amazonaws.com`), enforcing `obs_date <= reference_date` temporal leakage rules.

---

## 3. Files Created or Modified

### Backend (`services/api`)
- **Created:** [0017_add_sentinel1_tables.py](file:///c:/OpenFarm/OpenFarm/services/api/alembic/versions/0017_add_sentinel1_tables.py) — Alembic migration creating `sar_observations` + `idx_sar_obs_field_date` + `uq_sar_field_date_orbit`.
- **Modified:** [tables.py](file:///c:/OpenFarm/OpenFarm/services/api/app/models/tables.py) — Added `SarObservation` SQLAlchemy ORM model.
- **Created:** [sar_processing.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/sar_processing.py) — Provider preprocessing specs, linear/dB transforms, Lee `3x3` linear speckle filter, dual-pol RVI, linear ratios, proxy labels, and `SAR_DISPLAY_CONFIG`.
- **Created:** [sar.py (task)](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/sar.py) — Planetary Computer discovery, COG windowed clipping, COG upload, idempotent DB upsert, and same-orbit temporal delta calculation.
- **Modified:** [worker.py](file:///c:/OpenFarm/OpenFarm/services/api/app/worker.py) — Registered `"app.tasks.sar"` in Celery worker.
- **Modified:** [monitoring.py](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/monitoring.py) & [share.py](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/share.py) — Added `SAR_DISPLAY_CONFIG` tile colormap/rescale support for `VV`, `VH`, `RVI`.
- **Created:** [multimodal_features.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/multimodal_features.py) — Field multimodal snapshot + pilot point extractor (`run_pilot_point_extraction`) with Copernicus DEM GLO-30 terrain.
- **Created:** [sar.py (schema)](file:///c:/OpenFarm/OpenFarm/services/api/app/schemas/sar.py) & [sar.py (router)](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/sar.py) — FastAPI schemas & routes for scenes, jobs, timeseries, and multimodal pilot.
- **Modified:** [main.py](file:///c:/OpenFarm/OpenFarm/services/api/app/main.py) — Mounted `sar.router` under `/v1`.
- **Created:** [test_sentinel1_integration.py](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_sentinel1_integration.py) — Unit tests for Sentinel-1 physics, speckle filtering, provider guards, RVI, and proxy labels.
- **Generated Pilot Data:** [multimodal_pilot_samples.json](file:///c:/OpenFarm/OpenFarm/services/api/data/pilot/multimodal_pilot_samples.json) — Extracted 8-sample SHC + WoSIS pilot feature set.

### Frontend (`apps/web`)
- **Modified:** [api.ts](file:///c:/OpenFarm/OpenFarm/apps/web/src/lib/api.ts) — Added `SarObservation`, `SarTimeSeriesResponse`, `SarSceneDiscoveryItem`, `sarApi`.
- **Created:** [sar-chart.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/components/charts/sar-chart.tsx) — ECharts dual-axis chart displaying `VV (dB)`, `VH (dB)`, and `RVI`.
- **Created:** [sar-tab.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/components/field/sar-tab.tsx) — Full Sentinel-1 Radar dashboard panel (orbit selector, `VV`/`VH`/`RVI` map toggles, KPI cards, same-orbit deltas, proxy disclaimers, time-series chart, acquisition table, scientific limitations).
- **Modified:** [page.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/app/[locale]/(authenticated)/farms/[id]/fields/[fieldId]/page.tsx) — Added `"radar"` tab, `"S1": "Sentinel-1 RTC"`, and `addSarOverlay`/`removeSarOverlay`.
- **Modified:** [en.json](file:///c:/OpenFarm/OpenFarm/apps/web/messages/en.json) & [es.json](file:///c:/OpenFarm/OpenFarm/apps/web/messages/es.json) — Added localized `fieldDetail.tabRadar` and `radar.*` strings.

---

## 4. Preprocessing Methods & Double-Preprocessing Avoidance

`PROVIDER_PREPROCESSING_SPECS` explicitly separates upstream provider operations from downstream OpenFarm operations:

- **Planetary Computer `sentinel-1-rtc` (Active Runtime):**
  - *Applied Upstream:* Orbit file (`RESORB`), thermal noise removal, border noise removal, radiometric calibration, radiometric terrain flattening (`gamma0`), Range-Doppler terrain correction at 10 m (`float32` linear power).
  - *Applied Downstream:* Invalid/border pixel masking (`<= 1e-7` or `> 100.0` linear power masked to `NaN`), `3x3` Lee speckle filter in linear power (`ENL = 4.4`), field polygon masking, linear ratios & `RVI_dp`, linear-to-dB conversion for display/storage, and COG generation.
- **Google Earth Engine `COPERNICUS/S1_GRD` (Registered Secondary Spec):**
  - Marked `native_domain: "decibel"`; `normalize_to_linear_power` inverts dB back via `10^(dB/10)` before polarimetric ratios/RVI so decibel values are never fed directly into linear equations or double-calibrated.

---

## 5. Mathematical Formulas and Units

All polarimetric filtering and ratios are executed strictly in **linear power ($\gamma^0_{\text{linear}}$)** prior to logarithmic transformation:

1. **Decibel & Linear Conversions:**
   $$\gamma^0_{\text{dB}} = 10 \cdot \log_{10}(\gamma^0_{\text{linear}}), \qquad \gamma^0_{\text{linear}} = 10^{\gamma^0_{\text{dB}} / 10}$$
2. **Lee Local-Statistics Speckle Filter (`3x3` window, $ENL = 4.4$ for S1 IW GRDH):**
   - Speckle noise variance coefficient: $C_u^2 = \frac{1}{\text{ENL}} = \frac{1}{4.4} \approx 0.2273$
   - Local coefficient of variation: $C_i^2 = \frac{\text{Var}_{\text{local}}}{\mu_{\text{local}}^2}$
   - Adaptive weight: $W = \max\!\left(0,\ 1 - \frac{C_u^2}{C_i^2}\right)$ when $C_i^2 > C_u^2$, else $0$
   - Output: $\hat{I} = \mu_{\text{local}} + W (I - \mu_{\text{local}})$ (NaN pixels excluded from local box moments and preserved as NaN)
3. **Dual-Polarization Polarization Ratios (Linear Power, dimensionless):**
   $$\text{VV/VH}_{\text{linear}} = \frac{\overline{\gamma^0_{\text{VV, linear}}}}{\overline{\gamma^0_{\text{VH, linear}}}}, \qquad \text{VH/VV}_{\text{linear}} = \frac{\overline{\gamma^0_{\text{VH, linear}}}}{\overline{\gamma^0_{\text{VV, linear}}}}$$
4. **Dual-Polarization Radar Vegetation Index ($\text{RVI}_{\text{dp}}$, Nasirzadehdizaji / Mandal formulation, clipped to $[0.0, 2.0]$):**
   $$\text{RVI}_{\text{dp}} = \frac{4 \cdot \gamma^0_{\text{VH, linear}}}{\gamma^0_{\text{VV, linear}} + \gamma^0_{\text{VH, linear}}}$$
5. **Same-Orbit Temporal Deltas (computed strictly within identical `(orbit_state, relative_orbit)`):**
   $$\Delta \text{VV}_{\text{dB}} = \text{VV}_{\text{dB}}(t) - \text{VV}_{\text{dB}}(t_{\text{prev, same orbit}}), \quad \Delta \text{VH}_{\text{dB}} = \text{VH}_{\text{dB}}(t) - \text{VH}_{\text{dB}}(t_{\text{prev, same orbit}}), \quad \Delta \text{RVI} = \text{RVI}(t) - \text{RVI}(t_{\text{prev, same orbit}})$$

---

## 6. Real Satellite Acquisition & Field Verification Results

### Field 43 (`AgriFusion Test Farm`, `a59c6675-47e0-4c0d-8e6f-a9227a7b2564`, `4.47 ha`)
- **Scenes Discovered (`2026-07-01..2026-12-10`):** **13 scenes** (`descending`, relative orbit `#92`, `10.0 m`, `VV,VH`, `100.0%` valid pixels across all 13 dates, including **5 post-monsoon scenes in Oct–Dec 2026** filling the Sentinel-2 cloud gap after `2026-09-29`).

| Acquisition Date | Platform / Orbit | VV Mean (dB) | $\Delta\text{VV}$ (dB) | VH Mean (dB) | RVI Mean | VH/VV (lin) | VV/VH (lin) | Proxy Labels |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 2026-07-12 | desc #92 | -10.6669 | — | -15.7049 | 0.9791 | 0.3098 | 3.2284 | dense_canopy / moderate_surface |
| 2026-08-05 | desc #92 | -10.8855 | +0.0657 | -15.8309 | 0.9985 | 0.3343 | 2.9916 | dense_canopy / moderate_surface |
| 2026-09-10 | desc #92 | -9.7071 | +1.4113 | -16.0249 | 0.7856 | 0.2502 | 3.9962 | dense_canopy / moderate_surface |
| 2026-10-04 | desc #92 | -10.1710 | -1.2969 | -16.4478 | 0.7843 | 0.2481 | 4.0311 | dense_canopy / moderate_surface |
| 2026-10-16 | desc #92 | -7.6926 | +2.4784 | -14.0034 | 0.7836 | 0.2391 | 4.1832 | dense_canopy / elevated_surface |
| 2026-10-28 | desc #92 | -8.3398 | -0.6472 | -14.0813 | 0.8671 | 0.2608 | 3.8348 | dense_canopy / elevated_surface |
| 2026-11-09 | desc #92 | -7.2758 | +1.0640 | -13.6499 | 0.7744 | 0.2220 | 4.5043 | dense_canopy / elevated_surface |
| 2026-11-21 | desc #92 | -9.3197 | -2.0439 | -15.7513 | 0.7616 | 0.2320 | 4.3098 | dense_canopy / moderate_surface |
| **2026-12-03** | **S1D desc #92** | **-8.7981** | **+0.5216** | **-15.2224** | **0.7724** | **0.2417** | **4.1369** | dense_canopy / moderate_surface |

- **TiTiler PNG Tile Verification (`15/23600/15131.png` on `2026-12-03`):**
  - `vv_tile_url` (`colormap_name=gray&rescale=-22.0,-2.0`): `HTTP 200`, `image/png`, `1609 bytes`
  - `vh_tile_url` (`colormap_name=gray&rescale=-28.0,-8.0`): `HTTP 200`, `image/png`, `1637 bytes`
  - `rvi_tile_url` (`colormap_name=ylgn&rescale=0.0,1.2`): `HTTP 200`, `image/png`, `2646 bytes`
- **Repeated-Ingestion Idempotency:** Re-running Field 43 SAR ingestion (`2026-09-01..2026-12-10`, job `42158dc9-4067-4767-bda2-a8ee91bd2367`) completed all 4 pipeline stages (`scene_search`, `download_bands`, `compute_sar`, `write_cog`); record count stayed **before = 13, after = 13**.

### Field 11 (`0286c521-7539-4f3c-aafb-5fdc8b291653`, `0.98 ha`)
- **Scenes Ingested (`2026-09-01..2026-12-10`):** **8 scenes** (`descending #92`).
- Latest (`2026-12-03`): `VV = -8.8652 dB`, `VH = -15.1837 dB`, `RVI = 0.7718`.

---

## 7. API Endpoints

Verified live in OpenAPI (`/openapi.json`) and authenticated execution:

1. `GET /v1/fields/{field_id}/sar/scenes` — Discovers available Sentinel-1 RTC scenes (`date_from`, `date_to`, optional `orbit_state`).
2. `POST /v1/fields/{field_id}/jobs/sar` — Queues asynchronous Celery SAR download, processing, and COG generation job.
3. `GET /v1/fields/{field_id}/sar/timeseries` — Returns persisted Sentinel-1 observations, orbit summaries, TiTiler COG tile URLs, and same-orbit deltas.
4. `GET /v1/fields/{field_id}/sar/multimodal-pilot` — Returns unified multimodal feature snapshot (S1 SAR + S2 Optical + 30-day Weather + Copernicus DEM GLO-30 Terrain).

---

## 8. Frontend Changes

- Added **Radar (S1)** tab (`SarTab`) inside field detail view (`apps/web/src/app/[locale]/(authenticated)/farms/[id]/fields/[fieldId]/page.tsx`), plus `"S1": "Sentinel-1 RTC"` map badge.
- Interactive `VV (dB)`, `VH (dB)`, and `RVI` COG map overlays rendered via TiTiler alongside Field Boundary & S2 layers.
- ECharts time-series chart (`SarChart`) plotting dual-axis VV/VH backscatter (dB) and RVI, plus orbit filter selector, same-orbit delta readout, acquisition table, on-demand `Fetch Sentinel-1 SAR` job trigger, and explicit proxy/scientific limitation notices.

---

## 9. Pilot Multimodal AI/ML Feature Extraction Results

### Field 43 Snapshot (`GET /v1/fields/{field_id}/sar/multimodal-pilot`)
- **Sentinel-1 SAR:** `2026-12-03` (`descending #92`, `VV=-8.7981 dB`, `VH=-15.2224 dB`, `RVI=0.7724`, `delta_vv=+0.5216 dB`, `13` same-orbit observations).
- **Sentinel-2 Optical (latest clear scene `2026-09-29`):** `NDVI=0.4149`, `EVI=0.3242`, `SAVI=0.3015`, `NDWI=-0.4798`, `NDMI=-0.0492`.
- **Weather (30-day window ending `2026-12-08`, `29` days):** `precip=46.1 mm`, `et0=109.55 mm`, `temp_mean=24.52 °C`, `water_balance=-64.93 mm`, `moisture_balance_ratio=-0.57`.
- **Terrain (`cop-dem-glo-30`):** `elevation_m = 236.69 m`, `slope_deg = 1.07°`.

### Soil Point Pilot (`run_pilot_point_extraction`, 8 points saved to `multimodal_pilot_samples.json`)
- **5/5 SLUSI SHC GPS samples (2023–2024):** Matched contemporaneous Sentinel-1 RTC scenes strictly **1–7 days BEFORE soil sampling** (`contemporaneous_pre_sampling`, `VV` `-5.9784` to `-11.7063 dB`, `RVI` `0.6307..0.8560`, `elevation` `289.51..453.23 m`, `slope` `0.50°..1.44°`). Zero temporal leakage (`obs_date <= sampling_date`).
- **3/3 WoSIS India spatially-eligible horizons (`layer_808928`, `layer_808921`, `layer_808922`, sampled `1990`):** Matched baseline Sentinel-1 RTC (`descending #165`, `VV=-8.0025 dB`, `VH=-13.7291 dB`, `RVI=0.874`) and DEM (`514.42 m`, `1.65°`) and automatically flagged **`legacy_pre_sentinel1_baseline_warning`** with `spatial_uncertainty = "Circa 100 m"` so 1990 soil carbon/texture targets are not silently treated as contemporaneous with 2024 SAR backscatter.

---

## 10. Test Results & Container Health

- **Backend Unit Tests (`docker exec openfarm-api-1 python -m unittest discover -s tests -v`):** **24/24 passed in `0.053 s`** (`9` Phase 3 scientific fixes + `5` WoSIS + `5` SHC + `5` Sentinel-1 tests).
- **Frontend Verification (`openfarm-web` Docker build):** `next lint`, `tsc --noEmit`, and `next build` succeeded; `http://localhost:3000/` returned **HTTP 200**.
- **Existing Regression Endpoints Verified (`HTTP 200` on Field 43 & global summaries):**
  - `/healthz`, `/v1/fields/{f43}/layers?type=NDVI`, `/v1/fields/{f43}/soil`, `/v1/fields/{f43}/soil/shc-context`, `/v1/fields/{f43}/soil/wosis-nearby`, `/v1/fields/{f43}/weather/summary`, `/v1/wosis/summary`, `/v1/shc/summary`.
- **Docker Container Health (`docker compose -f docker-compose.yml -f docker-compose.dev.yml ps`):**
  - All 8 services running and healthy: `openfarm-api-1` (healthy), `openfarm-db-1` (healthy), `openfarm-minio-1` (`pgsty/silo:latest`, healthy), `openfarm-ml-processor-1` (healthy), `openfarm-processor-1` (healthy), `openfarm-redis-1` (healthy), `openfarm-tiler-1` (healthy), `openfarm-web-1` (healthy).

---

## 11. Remaining Scientific Limitations

1. **Uncalibrated Proxies Only:** C-band VV/VH backscatter and dual-pol RVI respond jointly to surface roughness, soil dielectric constant (moisture), crop geometry, and canopy water content. OpenFarm explicitly displays them as uncalibrated **structure and surface backscatter proxies**—not volumetric soil moisture, crop disease, or soil fertility.
2. **Missing Local Incidence Angle on Planetary Computer `sentinel-1-rtc` STAC Items:** The `sentinel-1-rtc` STAC item metadata for Field 43's Sentinel-1D passes omits `sar:incidence_angle` / `view:incidence_angle`, so `incidence_angle_deg` is stored cleanly as `null` rather than fabricated (though radiometric terrain flattening to $\gamma^0$ already reduces incidence-angle dependency; GEE `COPERNICUS/S1_GRD` exposes the per-pixel `angle` band, e.g. `41.3782°` on `2026-12-03`).
3. **Single-Orbit Dominated Observations:** Recent passes over Field 43 (`Jul–Dec 2026`) all came from `descending` orbit `#92`. If Ascending passes are later added over other Indian regions, downstream ML pipelines must either keep `(orbit_state, relative_orbit)` fixed or include orbit geometry + incidence angle as covariates.
4. **C-band Canopy Penetration Saturation:** Under very dense broadleaf/tall crops (high LAI/biomass), 5.4 GHz C-band radiation attenuates within the upper canopy, limiting bare-soil moisture sensitivity without multimodal fusion.
5. **Legacy Soil Temporal Mismatch:** Historical WoSIS profiles (`1963–2014`) predate Sentinel-1's launch (`2014+`) and must be used with caution (primarily for invariant terrain/static covariates rather than instantaneous SAR phenology) unless matched against contemporaneous 2023–2024 SLUSI SHC plots.
