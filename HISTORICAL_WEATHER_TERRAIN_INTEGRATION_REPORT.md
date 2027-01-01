# AgriFusion — Phase 4, Step 5: Historical Weather and Terrain Integration Report

**Date:** 2026-12-10  
**Project:** AgriFusion: Multimodal AI for Satellite-Based Precision Agriculture (OpenFarm codebase)  
**Scope Completed:** Phase 4 — Step 5 (`Historical Weather & Terrain Integration`)  
**Existing State Preserved:** Database volumes, auth sessions, AgriFusion Test Farm, Phase 3 scientific fixes, Sentinel-2, WoSIS India (`9,456` observations / `1,192` ML horizons), India Soil Health Card (`5,181,660` SLUSI GPS records / `374,146` village-year rows), Sentinel-1 SAR (`21` rows across Field 43 & 11), and Landsat 8/9 (`28` rows across Field 43 & 11). Neither Phase 4 Step 6 nor AI/ML model training was started.

---

## 1. Selected Data Sources, Licensing, and Spatial/Temporal Resolutions

### Historical Weather Sources Evaluated
| Source / Dataset | Access & Licensing | Spatial Resolution | Temporal Coverage & Latency | Role in AgriFusion |
|---|---|---|---|---|
| **Open-Meteo Historical Weather API (`archive-api.open-meteo.com/v1/archive`)** | Free non-commercial/academic REST access (`CC-BY-4.0`, Copernicus C3S ERA5/ERA5-Land), runs inside Docker without secrets | **~11.1 km (`0.1°`)** ERA5-Land / `0.25°` ERA5 regional grid | **1940-01-01 to present** (~5-day reanalysis lag) | **Selected primary runtime historical source** |
| **GEE `ECMWF/ERA5_LAND/DAILY_AGGR`** | Authenticated via project `agrifusion-513805` (Copernicus C3S Open License) | **11,132 m (`0.1°`)** | 1950–2026-12-01 (verified live on host) | Cross-validation & offline GEE batch option |
| **GEE `UCSB-CHG/CHIRPS/DAILY`** | Public Domain (UCSB CHG via GEE `agrifusion-513805`) | **5,566 m (`0.05°`)** | 1981–2026-10-31 (verified live on host; ~5-week lag) | High-res rainfall cross-check (lag limits real-time use) |
| **Copernicus CDS (`cds.climate.copernicus.eu`)** | Requires personal CDS credentials + async NetCDF queues | ~11.1 km (`0.1°`) | 1950–present | Redundant with Open-Meteo Archive + GEE ERA5-Land |

### Terrain Sources Evaluated
| Source / Dataset | Access & Licensing | Spatial Resolution & Datum | Field 43 Verification | Role in AgriFusion |
|---|---|---|---|---|
| **Copernicus DEM GLO-30 (`cop-dem-glo-30`)** | Element84 STAC + AWS Open Data HTTPS COG (`Copernicus DEM Free Open License`) | **30 m (1 arcsec)**, reprojected into local WGS84 UTM meters; EGM2008 datum | `236.93 m` (30 m UTM mean over polygon) | **Selected primary runtime DEM source** |
| **NASA SRTMGL1 v003 (`USGS/SRTMGL1_003`)** | Public Domain (`GEE project agrifusion-513805`) | **30 m (1 arcsec)**, EGM96 datum (Feb 2000 acquisition) | `241 m` point elevation | Vertical/datum cross-validation reference |

---

## 2. Weather and Terrain Variables, Mathematical Formulas, and Units

### Historical Weather Windows (`7, 14, 30, 60, 90` days strictly ending `obs_date <= reference_date`, excluding forecasts)
Implemented in [weather_features.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/weather_features.py):
- **Air Temperature:** `temp_mean_c`, `temp_min_c`, `temp_max_c` (`°C`)
- **Moisture & Atmosphere:** `precip_sum_mm` (`mm`), `rain_days` ($P \ge 1.0\text{ mm}$), `dry_days` ($P < 1.0\text{ mm}$), `rh_mean_pct` (`%`, `relative_humidity_2m_mean`), `wind_speed_max_mean_kmh` (`km/h`), `solar_radiation_sum_mj_m2` (`MJ/m²`), `et0_sum_mm` (`mm`, FAO-56 Penman-Monteith), `water_balance_mm` ($P - ET_0$, `mm`), `vpd_mean_kpa` & `vpd_max_kpa` (`kPa`).
  - Tetens VPD fallback when hourly VPD is absent:
    $$e_s(T) = 0.6108 \cdot \exp\!\left(\frac{17.27 \cdot T}{T + 237.3}\right), \qquad \text{VPD} = \max\!\left(0,\; e_s(T) \cdot \left(1 - \frac{\text{RH}}{100}\right)\right)$$
- **Thermal Time & Exposure:**
  - $\text{GDD}_{\text{daily}} = \max\!\left(0,\; \frac{T_{\max} + T_{\min}}{2} - 10.0\right)$ summed over each window (`°C·d`)
  - `heat_stress_days_gt35c` ($T_{\max} > 35°\text{C}$), `severe_heat_days_gt40c` ($T_{\max} > 40°\text{C}$), `cold_exposure_days_lt10c` ($T_{\min} < 10°\text{C}$), `frost_days_lt0c` ($T_{\min} < 0°\text{C}$).
- **ERA5-Land Soil Depths:** `soil_temp_0_7cm_mean_c`, `soil_temp_7_28cm_mean_c` (`°C`); volumetric soil moisture `soil_moisture_0_7cm_mean`, `soil_moisture_7_28cm_mean`, `soil_moisture_28_100cm_mean` ($\text{m}^3/\text{m}^3$). Fixed OpenFarm Archive worker mapping in [weather.py (task)](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/weather.py) so Archive backfills query ERA5-Land `0_to_7cm`, `7_to_28cm`, `28_to_100cm` + `relative_humidity_2m_mean` and separate NWP forecast rows (`source_dataset = 'open_meteo_forecast_nwp'`) from historical archive rows (`'era5_land_archive'`).

### Projected-UTM Terrain Features (`30 m × 30 m` Grid in Local EPSG:326xx/327xx)
Implemented in [terrain_features.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/terrain_features.py):
- **Elevation (`m`):** Mean, median, min, max, stddev, local relief ($\max - \min$).
- **Slope & Aspect (Horn, 1981 `3×3` weighted differences in metric UTM meters `dx = dy = 30.0 m`):**
  - $\text{slope}_{\text{deg}} = \arctan\!\sqrt{(\partial z/\partial x)^2 + (\partial z/\partial y)^2} \cdot \frac{180}{\pi}$, $\text{slope}_{\%} = 100 \cdot \tan(\beta)$
  - Circular polygon mean azimuth $\alpha \in [0°, 360°)$ clockwise from North, **Northness** $=\cos\alpha \in [-1, +1]$, **Eastness** $=\sin\alpha \in [-1, +1]$.
- **Terrain Ruggedness Index (Riley et al., 1999, `m`):** $\text{TRI} = \sqrt{\sum_{i=-1}^1\sum_{j=-1}^1 (z_{ij} - z_{00})^2}$.
- **Topographic Position Index (Weiss, 2001, `m`):** `tpi_150m` (`5×5`) and `tpi_300m` (`11×11`) elevation anomaly vs local neighborhood.
- **Zevenbergen & Thorne (1987) Curvatures (`1/100 m`):** `profile_curvature`, `plan_curvature`, and `mean_curvature`.
- **Topographic Wetness Index (`TWI` proxy):** Barnes et al. (2014) Priority-Flood depression filling + steepest-descent D8 flow accumulation over a `3 km × 3 km` (`100 × 100` 30 m) local DEM window:
  $$\text{TWI} = \ln\!\left(\frac{a}{\max(\tan\beta, 0.005)}\right)$$
  Explicitly labeled `drainage_proxy_label = "terrain_derived_twi_proxy_not_measured_drainage"`.

---

## 3. Files Created/Modified & Database/API Changes

- **Migration:** [0019_add_weather_terrain_tables.py](file:///c:/OpenFarm/OpenFarm/services/api/alembic/versions/0019_add_weather_terrain_tables.py) (`alembic current = 0019 (head)`): added `relative_humidity_mean` & `source_dataset` to `weather_daily`, created `field_terrain` (`FieldTerrain` in [tables.py](file:///c:/OpenFarm/OpenFarm/services/api/app/models/tables.py), `uq_field_terrain_field`).
- **Backend Core & Tasks:**
  - Created [weather_features.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/weather_features.py) & [terrain_features.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/terrain_features.py).
  - Updated [weather.py (task)](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/weather.py), [weather.py (schema)](file:///c:/OpenFarm/OpenFarm/services/api/app/schemas/weather.py), [weather.py (router)](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/weather.py), [landsat_processing.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/landsat_processing.py), [landsat.py (task)](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/landsat.py), and [multimodal_features.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/multimodal_features.py).
  - Created [test_weather_terrain_integration.py](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_weather_terrain_integration.py) and updated [test_landsat_integration.py](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_landsat_integration.py).
- **New/Extended API Endpoints:**
  - `GET /v1/fields/{field_id}/weather/windows` — returns pure historical `7d/14d/30d/60d/90d` windows ending `reference_date` (no forecasts) with regional reanalysis disclaimer.
  - `GET /v1/fields/{field_id}/terrain` — returns cached or freshly computed projected-UTM DEM features (`field_terrain`).
  - `POST /v1/fields/{field_id}/terrain/refresh` — idempotently recomputes `field_terrain`.
  - `GET /v1/fields/{field_id}/landsat/multimodal-pilot` — now returns full `modality_availability` masks, `weather_windows`, and projected-UTM `terrain`.
- **Frontend UI:**
  - Extended [api.ts](file:///c:/OpenFarm/OpenFarm/apps/web/src/lib/api.ts), [weather-tab.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/components/field/weather-tab.tsx), [en.json](file:///c:/OpenFarm/OpenFarm/apps/web/messages/en.json), and [es.json](file:///c:/OpenFarm/OpenFarm/apps/web/messages/es.json).
  - Created [terrain-section.tsx](file:///c:/OpenFarm/OpenFarm/apps/web/src/components/field/terrain-section.tsx) (elevation relief, UTM slope, compass aspect SVG rose, Northness/Eastness, TRI, TPI, curvature, TWI proxy, and regional/resolution disclaimers) embedded inside the **Weather & Terrain** tab alongside interactive `7d/14d/30d/60d/90d` historical window toggles.

---

## 4. Resolution of Previous Scientific Inconsistencies (Requirement 8)

1. **Inconsistency #1 (1990 WoSIS Horizons vs Modern Satellite Dates):**
   - *Root cause:* In Step 3/Step 4, `run_pilot_point_extraction` substituted `baseline_ref = date(2024, 10, 15)` on historical WoSIS horizons, causing 1990 soil carbon/texture samples to pull 2024 Sentinel-1/2/Landsat acquisitions.
   - *Fix & Regression Test:* Added `parse_exact_sampling_date` and `check_sensor_temporal_eligibility` (`S1 >= 2014-10-01`, `S2 >= 2015-07-01`, `Landsat >= 2013-04-01`, `ERA5 sub-annual windows >= 1940-01-01` requiring exact `YYYY-MM-DD`). Pre-launch or year-only `"1990"` WoSIS records now return `available = False` with explicit `excluded_reason` (`predates_sentinel1_launch_year_2014`, `imprecise_sampling_date_year_only_for_subannual_windows`), preserving only valid static Terrain (`terrain_dem: True`) and Soil Lab targets. Verified in `test_inconsistency_1_regression_1990_wosis_excluded_from_modern_satellites`.

2. **Inconsistency #2 (Field 43 Area `4.47 ha` vs `7.38` Native Thermal Pixels):**
   - *Root cause:* Landsat 30 m windowed gridding padded bounds and applied `all_touched=True` (`82` pixels × `900 m²` = `7.38 ha` intersecting footprint, +65% over Field 43's true `4.47 ha` polygon), and `compute_independent_thermal_pixels` reported `7.38` as native 100 m thermal pixels.
   - *Fix & Regression Test:* Refactored `compute_independent_thermal_pixels` to compute both `resampled_intersecting_area_ha` (`7.38 ha` 30 m grid footprint stored in provenance) and polygon-capped `native_thermal_pixel_area_equivalents = round(min(intersecting_ha, clear_fraction * field_area_ha), 2)` (`1 ha = 1` native 100 m TIRS pixel). Re-running Field 43 and Field 11 Landsat ingestion updated DB records cleanly: **Field 43 (`4.47 ha`) -> `4.47` native TIRS equivalents (`warn = False`)**, **Field 11 (`0.98 ha`) -> `0.98` native TIRS equivalents (`warn = True`)**. Verified in `test_indices_bsi_st_qa_and_resolution_warning`.

---

## 5. Field 43 & Field 11 Live Verification Results

### Historical Weather Archive Backfill & Windows (`reference_date = 2026-12-09`, `11.1 km` ERA5-Land)
- **Field 43 Repeated Backfill Idempotency:** Two consecutive `fetch_weather_for_field(..., backfill_days=95)` runs both upserted `96` rows cleanly with **`0` duplicate dates** (`weather_daily` total rows = `368`, max date = `2026-12-10`).
- **Field 43 Verified Windows (`100%` day coverage on every window):**
  - **7d:** Mean `23.64 °C` (`16.1–29.7`), Rain `0.3 mm`, ET₀ `26.04 mm`, WB `-25.74 mm`, RH `80.6%`, VPD `0.691 kPa`, GDD `99.2 °C·d`, Rad `125.49 MJ/m²`, Soil Moisture (0–7 cm) `0.224 m³/m³`.
  - **14d:** Mean `24.06 °C`, Rain `7.6 mm`, ET₀ `51.25 mm`, WB `-43.65 mm`, GDD `204.25 °C·d`, SM `0.236`.
  - **30d:** Mean `24.45 °C`, Rain `46.1 mm`, ET₀ `113.20 mm`, WB `-67.10 mm`, RH `77.9%`, VPD `0.795 kPa`, GDD `450.55 °C·d`, Rad `541.32 MJ/m²`, SM `0.225`.
  - **60d:** Mean `25.25 °C`, Rain `238.2 mm`, ET₀ `221.72 mm`, WB `+16.48 mm`, GDD `951.85 °C·d`, SM `0.280`.
  - **90d:** Mean `26.26 °C` (`16.1–35.8`), Rain `316.6 mm`, ET₀ `368.93 mm`, WB `-52.33 mm`, RH `78.2%`, VPD `0.866 kPa`, GDD `1521.25 °C·d`, Rad `1685.22 MJ/m²`, SM `0.274`, Heat `>35°C = 3 days`.
- **Field 11 (`90d`):** Mean `26.22 °C`, Rain `316.6 mm`, ET₀ `368.72 mm`, WB `-52.12 mm`, GDD `1516.95 °C·d`, Heat `>35°C = 2 days`.

### Projected-UTM Terrain (`EPSG:32644`, `cop-dem-glo-30` `30 m`, `field_terrain` rows = `2`)
- **Field 43 (`4.47 ha`):** Elevation `236.93 m` (`235.34–238.06 m`, relief `2.72 m`), Slope `0.71°` (`1.25%`), Aspect `184.7°` (`N=-0.146, E=-0.012`), `TRI = 1.17 m`, `TPI150 = 0.01 m`, `TPI300 = 0.31 m`, Curvature (`prof=-0.005, plan=-0.003, mean=-0.002`), `TWI = 8.65` (proxy), Landform `flat_plain_or_low_relief`.
- **Field 11 (`0.98 ha`):** Elevation `242.47 m` (`241.01–243.70 m`, relief `2.69 m`), Slope `1.39°` (`2.42%`), Aspect `158.7°` (`N=-0.833, E=0.325`), `TRI = 2.06 m`, `TPI150 = 0.16 m`, `TPI300 = 1.25 m`, `TWI = 8.32` (proxy).

---

## 6. 100-Location Pilot Multimodal Feature Extraction Results

Executed `run_pilot_point_extraction(db, shc_limit=60, wosis_limit=40)` (`100` soil records across diverse Indian states/districts & historical epochs) and saved full output to [multimodal_pilot_100_step5.json](file:///c:/OpenFarm/OpenFarm/services/api/data/pilot/multimodal_pilot_100_step5.json) (`356.4 s`):

- **Record Composition:** `60` SLUSI SHC GPS samples (e.g., Anantnag in Jammu & Kashmir `2023-09-17..2023-12-09`) + `40` WoSIS India horizons (`30` `ml_spatial_eligible=True` + `10` coarse positional uncertainty horizons).
- **Completeness & Availability Counts (No synthetic substitution or forced completeness):**
  - `complete_all_modalities`: **60** (`60/60` SHC matched pre-sampling Sentinel-1, Sentinel-2, Landsat C2 L2, Open-Meteo ERA5-Land `7–90d` weather windows, UTM Terrain, and Soil Lab)
  - `partial_modality_availability`: **5** (`5/40` WoSIS horizons with exact historical `YYYY-MM-DD` dates such as `layer_599981` sampled **`1982-05-01`** matched genuine 1982 ERA5-Land `7–90d` weather windows + Terrain + WoSIS Lab while excluding modern satellites!)
  - `excluded_or_terrain_only_imprecise_or_pre_satellite`: **35** (`35/40` WoSIS legacy/year-only dates like `"1990"` extracted Terrain + Soil Lab while keeping `S1=False, S2=False, Landsat=False, Weather=False` with explicit `excluded_reason`)
  - **Per-modality totals:** `sentinel1_sar: 60`, `sentinel2_optical: 60`, `landsat_c2_l2: 60`, `weather_windows: 65`, `terrain_dem: 100`, `failed_all_external_modalities: 0`.

---

## 7. Test Results, DB Integrity & Docker Container Health

- **Backend Unit & Regression Tests (`docker exec openfarm-api-1 python -m unittest discover -s tests -v`):** **`Ran 31 tests in 0.163s — OK`** (`9` Phase 3 + `5` WoSIS + `5` SHC + `5` Sentinel-1 + `4` Landsat + `3` Weather/Terrain/Temporal tests).
- **Frontend Build Verification (`openfarm-web` Docker build):** `next lint`, `npm run type-check`, and `next build` passed; `http://localhost:3000/` returned **HTTP 200**.
- **DB Integrity & Regressions (All `HTTP 200`):** Preserved `wosis_observations = 9,456`, `shc_samples = 5,181,660`, `sar_observations = 21`, `landsat_observations = 28`, `field_terrain = 2`; all regression endpoints (`/healthz`, `/weather`, `/weather/windows`, `/terrain`, `/layers?type=NDVI`, `/sar/timeseries`, `/landsat/timeseries`, `/landsat/multimodal-pilot`, `/soil`, `/soil/shc-context`, `/soil/wosis-nearby`, `/wosis/summary`, `/shc/summary`) returned **HTTP 200**.
- **Docker Container Health (`docker compose ps`):** All 8 services (`api`, `db`, `minio`/`pgsty/silo`, `ml-processor`, `processor`, `redis`, `tiler`, `web`) are **Up (healthy)**.

---

## 8. Remaining Limitations and Blockers

1. **Coarse Regional Weather Grid (`~11.1 km` ERA5-Land):** Open-Meteo Archive / ERA5-Land reanalysis captures regional synoptic weather rather than microclimatic variation between adjacent smallholder plots (verified identical regional grid for nearby Field 43 and Field 11) and is not a substitute for physical AWS station gauges.
2. **Hydrological TWI Macro-Catchment Truncation:** The D8 Flow Accumulation grid runs over a local `3 km × 3 km` DEM tile; flat plains (`slope < 1°`) and fields drained by regional canals extending >1.5 km upstream carry higher aspect and TWI proxy uncertainty and never replace physical drainage inspection.
3. **Copernicus DEM GLO-30 DSM Bias & Epoch:** TanDEM-X (`2011–2015`, 30 m) measures Earth surface height including dense tree/building canopies (`236.93 m` vs SRTM `241 m` EGM96 on Field 43), rather than bare-earth LiDAR DTM.
4. **Legacy WoSIS Temporal Gap for Satellite Fusion:** Most legacy WoSIS India horizons (`1963–2012`) predate Sentinel-1/2 and Landsat 8, so only contemporaneous SHC (`2015+/2023–24`) or modern soil surveys can be used cleanly for dynamic satellite-soil ML training without risking temporal leakage.
5. **Remaining Blockers:** None for historical weather, terrain, or multimodal dataset assembly.
