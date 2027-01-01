# AgriFusion — Phase 4, Step 4: Landsat 8/9 Satellite Data Integration Report

**Date:** 2026-12-10  
**Project:** AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture (OpenFarm codebase)  
**Scope Completed:** Phase 4 — Step 4 (`Landsat 8 & 9 Collection 2 Level-2 Integration`)  
**Existing State Preserved:** Database volumes, auth sessions, AgriFusion Test Farm, Phase 3 scientific fixes, Sentinel-2, WoSIS India (`9,456` observations / `1,192` ML horizons), India Soil Health Card (`5,181,660` SLUSI GPS records / `374,146` village-year rows), and Sentinel-1 SAR records (`13` Field 43, `8` Field 11). No AI/ML model training or Phase 4 Step 5 was started.

---

## 1. Selected Data Sources, Provider Comparison, and Licensing

Four Landsat Collection 2 Level-2 providers were evaluated against `AgriFusion Test Farm` (`13.632542° N, 79.287573° E`):

| Provider / Dataset | Authentication & Cost | Products & Grid | Coverage (`Jul–Dec 2026`) | Runtime Decision |
|---|---|---|---|---|
| **Microsoft Planetary Computer `landsat-c2-l2`** (`USGS Public Domain`) | Free anonymous STAC + dynamic SAS token signing (`planetarycomputer.microsoft.com/api/stac/v1`), runs inside Docker with zero stored secrets | Unscaled `uint16` Collection 2 L2 COGs (`blue`, `green`, `red`, `nir08`, `swir16`, `swir22`, `lwir11` `ST_B10`, `qa_pixel`, `qa_radsat`, `qa` `ST_QA`, `emis`), 30 m grid / 100 m native TIRS | **30 WRS items** (`14` deduplicated L8/L9 dates over Field 43, WRS `143/050` & `143/051`, latest `2026-11-28`) | **Selected primary runtime provider** |
| **Google Earth Engine (`LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2`)** | Authenticated on host under project `agrifusion-513805` | Tier-1 C2 L2 SR + `ST_B10` with identical USGS Collection 2 scale/offset factors | **18 L8 scenes** (latest `2026-11-20`) + **18 L9 scenes** (latest `2026-11-28`) | Cross-validation & supported spec (`PROVIDER_LANDSAT_SPECS["gee_landsat_c2_l2"]`) |
| **Element84 Earth Search (`landsat-c2-l2`)** | STAC public; underlying `s3://usgs-landsat/...` COGs fail without AWS requester-pays credentials (`InvalidCredentials`) | C2 L2 COGs in requester-pays S3 | 30 STAC items | Not usable inside unauthenticated Docker |
| **USGS EarthExplorer / M2M API** | Requires USGS EROS login + bulk bundle staging | Official authoritative Collection 2 archive specification | Authoritative USGS reference | Reference standard for C2 L2 scaling & QA bitmasks |

**Licensing:** USGS Landsat Collection 2 Level-2 science products are **USGS Public Domain** (free, open redistribution under standard USGS attribution; Planetary Computer exposes metadata under `proprietary` redistribution STAC label).

---

## 2. Architecture, Database Migration, and Files Created/Modified

The integration mirrors Sentinel-1's modular isolation so Sentinel-2's `INDEX_REGISTRY` and Sentinel-1's `SarObservation` remain untouched:

### Database Migration ([0018_add_landsat_tables.py](file:///c:/OpenFarm/OpenFarm/services/api/alembic/versions/0018_add_landsat_tables.py))
- Applied non-destructively (`alembic current` verified at **`0018 (head)`**).
- Created `landsat_observations` (`LandsatObservation` in [tables.py](file:///c:/OpenFarm/OpenFarm/services/api/app/models/tables.py)) with:
  - Unique constraint `uq_landsat_field_date_platform` (`field_id`, `acquisition_date`, `platform`) + index `idx_landsat_obs_field_date`.
  - Dual resolution fields (`optical_resolution_m = 30.0`, `thermal_native_resolution_m = 100.0`, `thermal_distributed_resolution_m = 30.0`, `independent_thermal_pixels_est`, `small_field_thermal_warning`).
  - QA counts (`clear_pixel_count`, `total_pixel_count`, `cloud_masked_pixel_count`, `radsat_masked_pixel_count`), `ST_QA` uncertainty (`st_qa_kelvin_mean`), emissivity (`emissivity_mean`), scaled reflectance means, indices (`NDVI`, `EVI`, `SAVI`, `NDWI`, `NDMI`, `BSI`), `LST` (`°C` & `K`), inter-scene deltas (`delta_ndvi`, `delta_ndmi`, `delta_lst_c`), `thermal_stress_proxy`, Silo COG URIs (`rgb_cog_uri`, `ndvi_cog_uri`, `ndmi_cog_uri`, `lst_cog_uri`), and full provenance JSONB.

### Backend (`services/api`)
- **Created:** [0018_add_landsat_tables.py](file:///c:/OpenFarm/OpenFarm/services/api/alembic/versions/0018_add_landsat_tables.py) — Database migration.
- **Modified:** [tables.py](file:///c:/OpenFarm/OpenFarm/services/api/app/models/tables.py) — Added `LandsatObservation` ORM model.
- **Created:** [landsat_processing.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/landsat_processing.py) — USGS C2 L2 scale/offset resolver (zero double-scaling guard), `QA_PIXEL`/`QA_RADSAT` masking, `ST_QA` uncertainty extraction, spectral/thermal indices, 3-band True-Color `uint8` array generation, independent thermal pixel estimation, and `LANDSAT_DISPLAY_CONFIG`.
- **Created:** [landsat.py (task)](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/landsat.py) — Scene discovery & WRS row overlap deduplication (`T1` ahead of `T2`, then lower cloud cover), SAS signing, windowed 30 m grid alignment (nearest-neighbor for QA/integer bands, scaled bilinear for continuous bands), 3-band RGB + NDVI/NDMI/LST COG upload to Silo, `RasterLayer`/`FieldStat` sync, and idempotent upsert + temporal deltas.
- **Modified:** [worker.py](file:///c:/OpenFarm/OpenFarm/services/api/app/worker.py) — Registered `"app.tasks.landsat"`.
- **Created:** [landsat.py (schema)](file:///c:/OpenFarm/OpenFarm/services/api/app/schemas/landsat.py) & [landsat.py (router)](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/landsat.py) — FastAPI schemas & endpoints.
- **Modified:** [main.py](file:///c:/OpenFarm/OpenFarm/services/api/app/main.py) — Mounted `landsat.router` under `/v1`.
- **Modified:** [monitoring.py](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/monitoring.py) & [share.py](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/share.py) — Added `LANDSAT_DISPLAY_CONFIG` tile styling (`landsat_rgb` without colormap, `landsat_ndvi`, `landsat_ndmi`, `landsat_lst`).
- **Modified:** [multimodal_features.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/multimodal_features.py) — Added Landsat optical & thermal snapshot block, `extract_landsat_point_window_sync`, `extract_s2_point_window_sync`, `extract_open_meteo_point_weather_sync`, `SENSOR_HARMONIZATION_NOTE`, and multimodal pilot extraction.
- **Created:** [test_landsat_integration.py](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_landsat_integration.py) — Unit tests covering C2 L2 scaling, double-scaling prevention, `QA_PIXEL`/`QA_RADSAT` masking, index math, thermal uncertainty, and resolution warnings.

### Frontend (`apps/web`)
- **Modified:** [api.ts](file:///c:/OpenFarm/OpenFarm/apps/web/src/lib/api.ts) — Added `LandsatObservation`, `LandsatTimeSeriesResponse`, `LandsatSceneDiscoveryItem`, `landsatApi`.
- **Created:** [landsat-chart.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/components/charts/landsat-chart.tsx) — ECharts chart toggling between `LST (°C)` and `NDVI / NDMI / BSI`.
- **Created:** [landsat-tab.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/components/field/landsat-tab.tsx) — Full Landsat/Thermal dashboard (small-field TIRS warning banner, `L8/L9` filter, `RGB`/`NDVI`/`NDMI`/`LST` overlay toggles, KPIs with `ST_QA` uncertainty and valid/cloud % metrics, historical list, scientific disclaimers).
- **Modified:** [page.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/app/[locale]/(authenticated)/farms/[id]/fields/[fieldId]/page.tsx) — Added `"landsat"` tab, map overlays (`addLandsatOverlay`/`removeLandsatOverlay`), and `L8`/`L9` labels.
- **Modified:** [en.json](file:///c:/OpenFarm/OpenFarm/apps/web/messages/en.json) & [es.json](file:///c:/OpenFarm/OpenFarm/apps/web/messages/es.json) — Localized `tabLandsat` and `landsat.*` messages.

---

## 3. Preprocessing Methods, Mathematical Formulas, and Units

1. **Collection 2 Level-2 Scaling (verified against STAC `raster:bands`, GeoTIFF headers, and array dtype/range to guarantee zero double-scaling):**
   - Optical Surface Reflectance (`blue`, `green`, `red`, `nir08`, `swir16`, `swir22`, dimensionless $\in [0, 1]$, `nodata = 0`):
     $$\text{SR} = \text{DN} \times 0.0000275 - 0.2$$
   - Surface Temperature (`lwir11` / `ST_B10`, `nodata = 0`, bounded to $[180\text{ K}, 360\text{ K}]$):
     $$\text{ST}_{\text{K}} = \text{DN} \times 0.00341802 + 149.0, \qquad \text{LST}_{\text{°C}} = \text{ST}_{\text{K}} - 273.15$$
   - Surface Temperature Quality (`qa` / `ST_QA`, `int16`, `nodata = -9999`): $\text{ST}_{\text{QA}} (\text{K}) = \text{raw} \times 0.01$
   - Surface Emissivity (`emis`, `int16`, `nodata = -9999`): $\varepsilon = \text{raw} \times 0.0001$

2. **Quality Assessment Masking (`Resampling.nearest` preserved on discrete integer bands):**
   - `QA_PIXEL`: Reject Fill (`bit 0`), Dilated Cloud (`bit 1`), Cirrus (`bit 2`), Cloud (`bit 3`), Cloud Shadow (`bit 4`), Snow (`bit 5`); `bit 7` (Water) preserved so surface-water `NDWI` functions accurately.
   - `QA_RADSAT`: Reject optical/cirrus/dropped saturation bits (`mask = 0x037F`).

3. **Agricultural & Thermal Indicators:**
   - $\text{NDVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}}$
   - $\text{EVI} = 2.5 \times \frac{\text{NIR} - \text{Red}}{\text{NIR} + 6\cdot\text{Red} - 7.5\cdot\text{Blue} + 1}$
   - $\text{SAVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red} + 0.5} \times 1.5$
   - $\text{NDWI} = \frac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}}$ (McFeeters surface-water indicator)
   - $\text{NDMI} = \frac{\text{NIR} - \text{SWIR1}}{\text{NIR} + \text{SWIR1}}$ (Gao vegetation-moisture indicator)
   - $\text{BSI} = \frac{(\text{SWIR1} + \text{Red}) - (\text{NIR} + \text{Blue})}{(\text{SWIR1} + \text{Red}) + (\text{NIR} + \text{Blue})}$ (Bare Soil Index)
   - Independent 100 m TIRS pixels estimate:
     $$N_{\text{thermal, indep}} = \frac{N_{\text{clear, 30 m}} \times 900\text{ m}^2}{10{,}000\text{ m}^2}$$
     Small-field thermal warning triggers when field area $< 3.0\text{ ha}$ or $N_{\text{thermal, indep}} < 3.0$.

---

## 4. Real Satellite Acquisitions, Field 43 & Field 11 Verification, and Sentinel-1 Clarification

### Field 43 (`4.47 ha`, `a59c6675-47e0-4c0d-8e6f-a9227a7b2564`)
- **Discovered & Processed (`2026-07-01..2026-12-10`):** **14 scenes** (`7` Landsat-8 + `7` Landsat-9; WRS `143/050` & `143/051`); `small_field_thermal_warning = False` (clear dates span `7.11–7.38` independent 100 m TIRS pixels).
- Representative verified progression:
  - `2026-07-15` (L8, `100%` clear): `NDVI=0.4278`, `NDMI=-0.0098`, `BSI=0.0832`, `LST=39.87 °C` (`ST_QA=3.197 K`, `emis=0.9735`)
  - `2026-07-23` (L9, `100%` clear): `NDVI=0.4300`, `BSI=0.0982`, `LST=45.59 °C` (`min=41.56`, `max=50.09`) -> `elevated_lst_low_moisture_proxy`
  - `2026-08-16` (L8, `96.34%` clear): `NDVI=0.3989`, `LST=29.90 °C` (`-15.70 °C` delta)
  - `2026-11-04` (L8, `100%` clear — fills post-Sep Sentinel-2 optical cloud gap): `NDVI=0.7806`, `EVI=0.5838`, `SAVI=0.5483`, `NDMI=+0.2938`, `BSI=-0.2329`, `LST=33.16 °C` (`ST_QA=3.963 K`)
  - `2026-11-12` (L9, `100%` clear): `NDVI=0.6631`, `NDMI=0.1892`, `BSI=-0.1310`, `LST=30.42 °C` (`min=26.26`, `max=36.70`, `ST_QA=2.191 K`, `emis=0.9805`) -> `cool_vegetated_surface_proxy`
  - Cloudy passes (`2026-10-03`, `10-11`, `10-19`, `10-27`, `11-28`) had `valid_pixel_pct = 0.0%` cleanly masked via `QA_PIXEL` (`insufficient_clear_pixels`).
- **TiTiler PNG Tiles (`15/23600/15131.png`, `2026-11-12`):**
  - `rgb_tile_url`: `HTTP 200 image/png`, `909 bytes`
  - `ndvi_tile_url`: `HTTP 200 image/png`, `1337 bytes`
  - `ndmi_tile_url`: `HTTP 200 image/png`, `1323 bytes`
  - `lst_tile_url`: `HTTP 200 image/png`, `1255 bytes`
- **Repeated-Ingestion Idempotency:** Re-running Field 43 Landsat job (`2026-10-01..2026-12-10`) completed with count **before = 14, after = 14**.

### Field 11 (`0.98 ha`, `0286c521-7539-4f3c-aafb-5fdc8b291653`)
- **Processed (`2026-07-01..2026-12-10`):** **14 scenes** (`7` L8 + `7` L9); `small_field_thermal_warning = True`.
- Latest clear (`2026-11-12` Landsat 9, `100%` clear): `NDVI=0.6858`, `LST=30.49 °C`, `ST_QA=2.249 K`, `independent_thermal_pixels_est = 1.89` (< 3 independent 100 m TIRS pixels, triggering UI thermal resolution advisory).

### Sentinel-1 Field 11 Date Range Clarification (Prompt Item 9)
- Database audit of `sar_observations` confirms Field 11 has **8 observations spanning `2026-09-10` to `2026-12-03`**.
- Re-querying both **Planetary Computer `sentinel-1-rtc`** and **Google Earth Engine `COPERNICUS/S1_GRD`** between `2026-11-20` and `2026-12-10` confirms only **two** Sentinel-1 acquisitions over Field 11 (`2026-11-21` and `2026-12-03`, `descending #92`). Because Sentinel-1 operates on a 12-day repeat cycle on this track (`Dec 3 + 12 days = Dec 15`), no acquisition existed between `2026-12-04` and `2026-12-10`. The prior wording referred to the *requested query range* (`2026-09-01..2026-12-10`) rather than an ingestion bug.

---

## 5. API Endpoints & Multimodal Pilot Extraction Results

- **OpenAPI Verified Routes:**
  - `GET /v1/fields/{field_id}/landsat/scenes`
  - `POST /v1/fields/{field_id}/jobs/landsat`
  - `GET /v1/fields/{field_id}/landsat/timeseries`
  - `GET /v1/fields/{field_id}/landsat/multimodal-pilot`
- **Field 43 Multimodal Snapshot (`/landsat/multimodal-pilot`):** Returned synchronized `sentinel1_sar` (`2026-12-03`), `sentinel2_optical` (`2026-09-29`), `landsat_c2_l2` (`2026-11-12`, `LST=30.42 °C`, `NDVI=0.6631`, `ST_QA=2.191 K`), `weather_30d` (`46.1 mm` precip, `24.52 °C`), `terrain` (`236.69 m`, `1.07°`), and `soilgrids_250m_estimate` (kept separate).
- **8-Point Pilot Extraction ([multimodal_pilot_samples_step4.json](file:///c:/OpenFarm/OpenFarm/services/api/data/pilot/multimodal_pilot_samples_step4.json)):**
  - **5/5 SLUSI SHC GPS samples (Nov 2023 – May 2024):** All 5 points matched **every modality** (`S1`, `S2`, `Landsat C2 L2`, `Open-Meteo ERA5 30d`, `Copernicus DEM`), with strict `obs_date <= sampling_date` enforcement (`contemporaneous_pre_sampling`). Example (`28_502_shc_2023-24.1`, sampled `2023-11-26`): `S1 2023-11-23 (VV=-8.94 dB)`, `S2 2023-10-25 (NDVI=0.4108)`, `Landsat-9 2023-11-11 (NDVI=0.3584, LST=42.46 °C)`, `Weather 27.38 °C`, `DEM 306.91 m`.
  - **3/3 WoSIS India spatially-eligible horizons (`layer_808928`, `layer_808921`, `layer_808922`, `1990`):** Extracted `S1 (2024-10-12)`, `S2 (2024-10-02, NDVI=0.3367)`, `Landsat (2024-10-12, NDVI=0.4377, LST=35.09 °C)`, `Weather`, and `DEM (514.42 m)`, explicitly flagged `legacy_pre_modern_satellite_baseline_warning` with `spatial_uncertainty = "Circa 100 m"`.

---

## 6. Test Results & Docker Container Health

- **Backend Unit Tests (`docker exec openfarm-api-1 python -m unittest discover -s tests -v`):** **`Ran 28 tests in 0.068s — OK`** (`9` Phase 3 + `5` WoSIS + `5` SHC + `5` Sentinel-1 + `4` Landsat tests).
- **Frontend Verification (`openfarm-web` build):** `next lint`, `npm run type-check` (`tsc --noEmit`), and `next build` passed cleanly; `http://localhost:3000/` returned **HTTP 200**.
- **Database Integrity & Regressions:** Preserved `wosis_observations = 9,456`, `shc_samples = 5,181,660`, `S1 Field 11 = 8`, `LS Field 43 = 14`, `LS Field 11 = 14`; all regression endpoints (`/healthz`, `/layers?type=NDVI`, `/sar/timeseries`, `/soil`, `/soil/shc-context`, `/soil/wosis-nearby`, `/weather/summary`, `/wosis/summary`, `/shc/summary`) returned **HTTP 200**.
- **Docker Health (`docker compose -f docker-compose.yml -f docker-compose.dev.yml ps`):** All 8 services (`api`, `db`, `minio`/`pgsty/silo`, `ml-processor`, `processor`, `redis`, `tiler`, `web`) are **Up (healthy)**.

---

## 7. Scientific Limitations & Remaining Blockers

1. **Thermal vs Air/Canopy Temperature:** `ST_B10` retrieves radiometric **Land Surface Temperature** (composite of bare soil and sunlit/shaded canopy weighted by emissivity), NOT air temperature or physiological crop canopy temperature, and cannot diagnose crop disease or drought stress on its own.
2. **100 m Native Thermal Footprint on Smallholder Fields:** Even though Collection 2 distributes `ST_B10` on a 30 m grid, its native TIRS resolution is ~100 m (1.0 ha per pixel). Sub-3 ha parcels such as **Field 11 (0.98 ha)** contain `< 3` independent thermal pixels and suffer mixed-pixel thermal contamination from adjacent bunds/fallows.
3. **Planetary Computer Indexing Lag on Very Recent L8 Passes:** Live cross-check showed `LC08 2026-11-20` (`0.02%` cloud) present in GEE & Element84 STAC while Planetary Computer's latest indexed scene over Field 43 was `LC09 2026-11-28` (`14` scenes returned overall in Jul–Dec).
4. **Cross-Sensor Reflectance Differences:** In pilot extraction, Sentinel-2 MSI (`10 m`) and Landsat OLI (`30 m`) showed expected bandpass/footprint divergence (e.g., `0.3367` vs `0.4377` NDVI on `layer_808928`), confirming downstream AgriFusion ML features must keep sensors separated or apply HLS harmonization.
5. **Remaining Blockers:** None for Landsat C2 L2 field monitoring or pilot multimodal extraction.
