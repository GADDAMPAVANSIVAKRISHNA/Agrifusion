# OpenFarm Technical & Scientific Audit Report

**Audit Date:** 2026-12-08  
**Target Codebase:** `c:\OpenFarm\OpenFarm` (running Docker Compose dev stack)  
**Reference Test Scope (Read-Only):** `AgriFusion Test Farm` (`43bbf0c5-feb3-478e-a8a2-30308acb0fcc`, 24 active fields, Chittoor/Tirupati region, Andhra Pradesh, India; timezone `Asia/Kolkata`) & **Field 43** (`a59c6675-47e0-4c0d-8e6f-a9227a7b2564`, `4.4727 ha`, centroid `13.6325°N, 79.2876°E`)  
**Audit Policy:** Non-invasive inspection only. No source files, containers, or database records were modified during this audit.

---

## Executive Summary

OpenFarm provides a clean, modular, containerized geospatial platform (FastAPI + PostGIS + Redis/Celery + MinIO/Silo + TiTiler + Next.js 14) that successfully ingests real satellite imagery, reanalysis/NWP weather, and gridded soil data, and runs a genuine pretrained PyTorch deep-learning segmentation model (Fields of The World / FTW) for field boundary extraction.

However, a line-by-line technical and scientific audit against Field 43 reveals a critical distinction: **satellite retrieval, weather fetching, COG tiling, and FTW boundary segmentation are genuine data-driven pipelines, whereas nearly all downstream "intelligence" endpoints (crop suitability, nutrient retention, SOC saturation, sampling zones, drought stress, and soil risk indicators) are deterministic, rule-based heuristics operating on global 250 m / coarse-grid priors.** In addition, several implementation bugs significantly distort scientific outputs right now:

| Area | Feature Classification | Verification Status | Key Verified Issue / Finding |
| :--- | :--- | :--- | :--- |
| **Sentinel-2 NDVI / NDWI** | Real EO pipeline | **Scientifically distorted (Post-04.00 offset bug)** | Applying Element84 STAC `offset: -0.1` double-subtracts the baseline offset (COGs already have it stripped), zero-clipping `B02`/`B03`/`B04` and pushing Field 43 NDVI to `0.67–0.998` (`max=1.0`) and NDWI to `-0.81 to -0.999`. |
| **Sentinel-2 EVI / SAVI** | Real EO pipeline | **Partially fixed (mixed history)** | Reprocessed 2026 EVI (`0.28–0.34`) and SAVI (`0.27–0.36`) sit in normal physical ranges (though shifted by the `-0.1` double-offset); pre-2026 un-reprocessed layers still retain raw-DN values (EVI ~`1.0`, SAVI up to `1.32`). |
| **FTW Boundary Detection** | **Trained ML model** (`EfficientNet-B5` UNet) | **Working (with heuristic confidence)** | Genuine PyTorch inference (`prue_efnetb5_ccby_checkpoint.ckpt`), but stored `confidence` is `area_m2 / (area_m2 + 1000)`, not model softmax probability. |
| **Historical Weather & 7d Forecast** | Reanalysis + NWP (`Open-Meteo`) | **Working (with GDD & Drought bugs)** | Real 365-day daily series fetched. **Bug:** UI shows `8146.4` GDD on 30d/90d/180d windows instead of true `SUM(gdd_daily)` (`457.4` / `1537.8` / `3363.0`). `drought_index` reaches `-14.53` due to missing $\sqrt{30}$ scaling. |
| **ISRIC SoilGrids + Rosetta PTF** | Global ML soil maps + **NN PTF** (`rosetta-soil`) | **Working (with SOC & AWC issues)** | Real 250 m SoilGrids WCS (6 depths) + Rosetta Model 3 (`FC`, `WP`, `Ksat`). **Bug:** `10×` underestimate in SOC stock (`* 0.01` instead of `* 0.1`), making 0–30 cm stock `5.7 t/ha` instead of `57.0 t/ha` and 0–200 cm `18.17` instead of `181.7 t/ha`. |
| **Nutrient Retention & Confidence** | Rule-based heuristic | **Misleading UI confidence** | `100%` (`1.0`) reflects rule-bucket score share (`0.60 / 0.60`), ignoring SoilGrids' `0.0` ("Low confidence") input quality score. |
| **Carbon Saturation** | Empirical / Rule-based | **Misleading (`100%` clamped)** | Compares 0–200 cm stock against topsoil-derived Hassink saturation (`* 0.01` bug + wrong `<20 µm` fraction assumption + arbitrary `0.6` depth divisor), clamping to `100.0%`. |
| **Sampling Zones** | Rule-based + Uncertainty misuse | **Scientifically invalid labels** | Conflates 0–5 cm model uncertainty (`Q95 - Q05`) with cross-depth/spatial variation, claiming `"pH varies by 4.4 units across depth"` when depth means span only `7.1–7.4` (`0.3` units). |
| **Crop Suitability** | Rule-based weighted scoring | **Poor fit for Indian agronomy** | Ranks **Olive #1 (`93.9`, excellent)** and **Wheat #7 (`81.4`, excellent)** in tropical Andhra Pradesh (`13.63°N`, `41.5°C` max); omits Kharif/Rabi seasons, irrigation, and salinity/EC. |
| **Soil-Weather Stress & Soil Alerts** | Rule-based | **Broken alert writer / contradictory text** | Stress status flips to `drought_stress` ("exceeds rootzone capacity") despite `62.27 mm < 142.4 mm AWC`. Soil alerts fail silently with `AttributeError` in `tasks/soil.py`. |

---

## 1. Data Providers, Endpoints, Resolutions, Units & Pipelines

| Domain | Provider & Endpoint | Underlying Product | Spatial Resolution | Temporal Resolution | Stored Units | Pipeline & Trigger | License & Attribution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Satellite Imagery** | Element84 Earth-Search STAC v1 (`https://earth-search.aws.element84.com/v1`), collection `sentinel-2-l2a` | ESA Copernicus Sentinel-2 L2A (BOA reflectance COGs) | 10 m (`B02`, `B03`, `B04`, `B08`); 20 m resampled (`SCL`) | ~5-day revisit; weekly lowest-cloud scene (`eo:cloud_cover < 20%`) | Dimensionless spectral indices (`NDVI`, `EVI`, `NDWI`: `[-1, 1]`; `SAVI`: `[-1.5, 1.5]`) | Field create (24-mo backfill, 90d chunks), manual index job (`POST /fields/{id}/jobs/index`), Celery Beat Mon `06:00 UTC` | **Copernicus Sentinel Data:** Free & open, attribution required. Element84 public AWS Open Data STAC. |
| **Boundary Detection Imagery** | Element84 Earth-Search (`sentinel-2-l2a`) + GitHub Release (`fieldsoftheworld/ftw-baselines` v3.1) | Sentinel-2 bi-temporal (`B04,B03,B02,B08 × 2`) + FTW `prue_efnetb5_ccby_checkpoint.ckpt` | ~10 m (latitude-adjusted pixel size; min `128×128 px`, max bbox `50 km²`) | Two seasonal windows (defaults: prev year `Mar–May` & `Aug–Oct`) | Polygonized `MultiPolygon` (`EPSG:4326`), area `ha` (`EPSG:6933`) | `POST /orgs/{org_id}/detect-boundaries` → Redis `ml` queue → `ml-processor` worker → `detected_boundaries` table | FTW `ccby` weights: **CC BY 4.0**; `ftw-tools` code: **MIT**. |
| **Historical Weather** | Open-Meteo Archive API (`https://archive-api.open-meteo.com/v1/archive`) | ECMWF / C3S ERA5 Reanalysis (~0.25° / ~25 km ERA5, ERA5-Land ~9 km blend) | Point query at field centroid (~9–25 km grid) | Hourly aggregated to daily (`1940–present`, ~1–5d archive lag patched with forecast API) | `°C`, `mm`, `MJ/m²`, `km/h`, `m³/m³`, `kPa`, `%`, `GDD (°C·day)` | Field create (365d backfill), `POST /fields/{id}/weather/backfill`, Celery Beat `08:00 UTC` (`fetch-weather-daily`) | **CC BY 4.0** (free for **non-commercial & public academic research** only, `≤10,000` calls/day, attribution *"Weather data by Open-Meteo.com"*). Self-host server is **AGPLv3**. |
| **Weather Forecast** | Open-Meteo Forecast API (`https://api.open-meteo.com/v1/forecast`, `models=best_match`) | Multi-model NWP blend (GFS/IFS/ICON) | Model-dependent (~9–25 km) | 7-day daily forecast (`forecast_days=7`, filtered `d > today`) | `°C`, `mm`, `km/h`, `%` | Live proxy on `GET /fields/{id}/weather?include_forecast=true` (not persisted to DB except 2d overlap merge) | Same Open-Meteo **CC BY 4.0** non-commercial/academic terms. |
| **Soil Properties (India / Global)** | ISRIC SoilGrids v2.0 WCS (`https://maps.isric.org/mapserv`) | Digital soil mapping (~240k global profiles + covariate ML) | **250 m** (~6.25 ha pixel; coarser than Field 43's `4.47 ha`) | Static global snapshot (6 GlobalSoilMap depths: `0–5` to `100–200 cm`) | `sand/silt/clay/cfvo` (`%`), `ph`, `soc/nitrogen` (`g/kg`), `bd` (`kg/dm³`), `cec` (`cmol/kg`) | Pooled `ThreadPoolExecutor(6)` WCS `GetCoverage` at centroid (`ESRI:54052` / `EPSG:152160`) → `soil.py` | **CC BY 4.0** (ISRIC World Soil Information). |
| **Soil Hydraulics (SoilGrids)** | Local `rosetta-soil >=0.3` (`Model 3`) + van Genuchten | Neural-network pedotransfer function (Schaap et al., 2001) | Point-applied per depth | Derived on ingestion | `Ksat` (`cm/day`), `FC`/`WP` (`vol %` at `33/1500 kPa`), `AWC` (`mm`) | `tasks/soil.py` `_apply_rosetta_to_layers()` | USDA/public-domain Rosetta methodology (`rosetta-soil` Python package). |
| **Soil Properties (US CONUS only)** | AWS Open Data S3 (`s3://polaris-soil-data`) | POLARIS probabilistic SSURGO + DSM | **30 m** COGs | Static (`p5`, `mean`, `p95`, 6 depths) | Native `%`, `pH`, `OM %`, `g/cm³`, `log10(cm/day)` | Used only when `24°≤lat≤50°` and `-125°≤lon≤-66°` (`soil_source_priority=auto`) | Public open dataset (Chaney et al.). **Inactive for India.** |

> [!NOTE]
> `SOILGRIDS_CONVERSIONS` in [soil.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/soil.py#L71-L82) accurately converts all 9 mapped SoilGrids variables (`0.1` for `sand/silt/clay/phh2o/soc/cec/cfvo`; `0.01` for `bdod/nitrogen`). An unmapped `ocd` entry (`factor: 0.1, unit: t/ha`) is never extracted.

---

## 2. Scientific Audit of Satellite Vegetation Indices (`NDVI`, `EVI`, `SAVI`, `NDWI`)

### 2.1 Implemented Formulas (`services/api/app/tasks/indices.py`)

Verified in [indices.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/indices.py#L18-L46):

- **NDVI:** $\frac{B08 - B04}{B08 + B04}$, clipped to `[-1.0, 1.0]` (standard Rouse et al., 1974).
- **EVI:** $2.5 \times \frac{B08 - B04}{B08 + 6.0\,B04 - 7.5\,B02 + 1.0}$ (with $|\text{denom}| > 10^{-4}$ guard), clipped to `[-1.0, 1.0]` (standard Huete et al., 2002: $G=2.5, C_1=6, C_2=7.5, L=1$).
- **SAVI:** $\frac{B08 - B04}{B08 + B04 + L} (1 + L)$ with default $L = 0.5$, clipped to `[-1.5, 1.5]` (Huete, 1988).
- **NDWI:** $\frac{B03 - B08}{B03 + B08}$, clipped to `[-1.0, 1.0]`. This is **McFeeters (1996) Green–NIR NDWI** (open surface water detection, where healthy green vegetation is strongly negative `-0.2` to `-0.8` and open water is positive), **NOT** Gao (1996) NIR–SWIR NDWI (`(B08 - B11)/(B08 + B11)`, leaf/canopy water content). The UI description in [en.json](file:///c:/OpenFarm/OpenFarm/apps/web/messages/en.json) was updated to document McFeeters `(Green - NIR) / (Green + NIR)`.

### 2.2 Radiometric Scaling & BOA Offset Bug (Verified on Live COGs)

While the equations in [indices.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/indices.py) expect physical bottom-of-atmosphere (BOA) surface reflectance ($\rho \in [0, 1]$), direct inspection of Field 43 STAC metadata and GeoTIFF pixel arrays revealed a critical upstream discrepancy in **Element84 Earth-Search Collection 1 (`sentinel-2-l2a`)**:

1. **Observed STAC metadata vs. Actual Pixel DNs:**
   - On `S2C_44PLA_20260117_0_L2A` (`2026-01-17`): `raster:bands` reports `scale: 0.0001, offset: -0.1`, yet raw COG digital numbers over Field 43 are `blue: min=184, p10=261.9, med=390.0, max=850` and `green: min=368, p10=497.0, med=636.5, max=1316`.
   - On `S2C_44PLA_20261004_0_L2A` (`2026-10-04`, `earthsearch:boa_offset_applied=True`): `raster:bands` still reports `offset: -0.1`, yet raw COG DNs are `blue: min=235, med=626.5, max=1309` and `green: min=449, med=1018.5, max=1979`.
   - Even on `S2A_44PLA_20260429_1_L2A` (`2026-04-29`, **`earthsearch:boa_offset_applied=False`**!): raw `blue` DNs over Field 43 are `min=219, med=570.5, max=1028`.
   - **Conclusion:** Element84's COG pipeline has **already harmonized/removed** the ESA Processing Baseline 04.00+ `+1000` radiometric offset from these pixel values (`DN = 10,000 * ρ`), while leaving erroneous `offset: -0.1` metadata in `raster:bands` (and unreliable `earthsearch:boa_offset_applied` flags).
2. **Impact on [pipeline.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/pipeline.py#L228-L230):**
   `data[valid] = np.clip(data[valid] * scale + offset, 0.0, 1.5)` subtracts `-0.1` a **second time**. Whenever `blue`, `green`, or `red` DN is `< 1000` (`ρ < 0.1`, normal for healthy agricultural crops), `DN * 0.0001 - 0.1` becomes negative and is clipped to **`0.0`**, corrupting band ratios:
   - `NDVI = (NIR - 0) / (NIR + 0) = +1.0`
   - `NDWI = (0 - NIR) / (0 + NIR) = -1.0`
3. **Live Post-Reprocess DB Evidence on Field 43 (`field_stats`):**
   - `2026-01-17` logs: `NDVI mean = 0.9984`, `NDWI mean = -0.9995`, `EVI mean = 0.3419`, `SAVI mean = 0.3604`
   - `2026-03-03` logs: `NDVI mean = 0.9320`, `NDWI mean = -0.9973`, `SAVI mean = 0.3127`
   - `2026-05-19` DB: `NDVI = 0.7911 (max=1.0)`, `NDWI = -0.9208 (min=-1.0)`, `EVI = 0.2917`, `SAVI = 0.3246`
   - `2026-09-29` DB: `NDVI = 0.6700 (max=1.0)`, `NDWI = -0.8141 (min=-1.0)`, `EVI = 0.3355`, `SAVI = 0.3603`
   - Furthermore, older **2024–2025 layers** on Field 43 (35–36 total layers spanning `2024-12-23` to `2026-09-29`) were not backfilled again during the partial 2026 test, so historical 2025 EVI (`~0.95–1.00`) and SAVI (`~1.2–1.32`) remain in the DB alongside the reprocessed 2026 layers (`2026-04-17` EVI still `0.9479` where a job hit SoftTimeLimit or predates completion).

### 2.3 Cloud Masking, Visualization Ranges & Anomaly Alerts

- **SCL Masking ([pipeline.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/pipeline.py#L249-L270)):** Masks classes `(0, 1, 3, 8, 9, 10)` (NoData, Saturated, Cloud Shadow, Medium Cloud, High Cloud, Cirrus) and skips scenes with `< 50%` clear field pixels. *Limitations:* `SCL` is native 20 m resampled via nearest-neighbor to 10 m with no morphological buffer/dilation around cloud edges (adjoining haze leakage possible), and bright bare soil or thin clouds at low solar angles can still slip through Sentinel-2's scene-level `SCL`. Scene selection uses whole-tile `eo:cloud_cover < 20%`, which missed clear windows during Northeast Monsoon (`2026-11-08` to `2026-12-08`, tiles 40.5%–98.9% cloudy).
- **Visualization Rescaling ([indices.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/indices.py#L93-L143) & [api.ts](file:///c:/OpenFarm/OpenFarm/apps/web/src/lib/api.ts)):**
  - `NDVI`: `rdylgn`, `[-0.2, 0.9]` | `EVI`: `rdylgn`, `[-0.2, 0.8]` | `SAVI`: `rdylgn`, `[-0.2, 0.8]` | `NDWI`: `rdbu`, `[-1.0, 1.0]`. Appropriate once BOA scaling without double-offset is fixed.
- **Vegetation Alert Logic ([pipeline.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/pipeline.py#L400-L475)):**
  - Rule 1: `current_mean < threshold` (`NDVI < 0.3`, `EVI < 0.2`, `SAVI < 0.25`, `NDWI < -0.85`). *Issue:* Under McFeeters NDWI, healthy dense canopy regularly reaches `-0.6` to `-0.8` (or `-0.9` with zero-clipping), so fixed absolute negative NDWI thresholds risk false alarms on healthy crops rather than water stress; likewise, harvest/plowing bare soil drops NDVI `< 0.3` naturally.
  - Rule 2: `drop_pct >= drop_pct` vs trailing `drop_window=4` observations (`rolling_avg > 0` check ignores NDWI drops since NDWI is negative). Does **not** verify phenology, harvest date, or management events, and [ndvi.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/ndvi.py) / [vegetation.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/vegetation.py) currently filter `FieldStat` cleanly by `RasterLayer.layer_type`.

---

## 3. Historical Weather GDD = 8146.4 & Water Balance Investigation

### 3.1 Exact Root Cause of `gdd_cumulative = 8146.4`

Live inspection of Field 43's `weather_daily` rows (`365` rows, `2025-12-08` to `2026-12-07`) proves **two separate bugs** combine to produce `8146.4`:

1. **Summary Endpoint Queries `MAX(gdd_cumulative)` Instead of Period `SUM(gdd_daily)` ([routers/weather.py](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/weather.py#L255)):**
   `_compute_summary()` computes `func.max(WeatherDaily.gdd_cumulative)` within `[start_date, end_date]` instead of `func.sum(WeatherDaily.gdd_daily)`. Consequently, **every window returns the identical lifetime ceiling (`8146.4`)**:
   - **True 30-day GDD sum** (`2026-11-08` to `2026-12-07`, 30 rows): **`457.4 °C·days`** (displayed: `8146.4`)
   - **True 90-day GDD sum** (`90 rows`): **`1537.8 °C·days`** (displayed: `8146.4`)
   - **True 180-day GDD sum** (`180 rows`): **`3363.0 °C·days`** (displayed: `8146.4`)
   - **True 365-day GDD sum** (`365 rows`): **`6625.6 °C·days`** (displayed: `8146.4`)
2. **Double-Accumulation in `tasks/weather.py` ([tasks/weather.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/weather.py#L274-L285)):**
   `fetch_weather_for_field()` seeds `cumulative_gdd` from `MAX(WeatherDaily.gdd_cumulative)` across the whole table before iterating over `backfill_days`. On Field 43, a previous partial weather run had left `1527.0` prior GDD, so on the very first day of the 365-day backfill (`2025-12-08`, `Tmin=18.6°C`, `Tmax=27.4°C`, `gdd_daily=13.0`), the database stored **`gdd_cumulative = 1540.0`**, accumulating to **`8146.4`** by `2026-12-07` (`1527.0 + ~6619.4`). Re-running backfill would compound this value repeatedly.

### 3.2 Additional Weather Pipeline Limitations

- **Fixed GDD Base (`10.0°C`) & No Ceiling Cap:** `_calculate_gdd()` uses `max(0, (Tmax + Tmin)/2 - 10.0)` with no upper cutoff (`30–35°C`), unsuitable for multi-crop Indian agronomy (e.g., Rabi wheat uses ~`4–5°C`, tropical crops saturate above `30–34°C`).
- **`drought_index` Scale Bug (`-14.53`) ([tasks/weather.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/weather.py#L390-L421)):**
  Computes `water_balance_30d_mm / stddev(daily_P - daily_ET0)` over a 30-day window. Dividing a **30-day cumulative sum** by a **1-day standard deviation** omits $\sqrt{30}$ scaling (and lacks multi-year climatological baseline), inflating magnitude ~5.5× and driving Field 43's index to `-14.53` rather than a valid `[-3, +3]` Z-score/SPEI. Additionally, `_update_water_balance()` uses `cutoff = today - 90 days`, leaving older backfill rows `NULL` and truncating the first 29 days of the 90-day window to partial sums.
- **Transient IPv6 Socket Failure on Recent Forecast Merge:** Logs showed `weather_recent_merge_failed error='[Errno 101] Network is unreachable'` inside Celery when merging `today`'s forecast during archive backfill (Docker bridge lacked IPv6 routing to one Open-Meteo endpoint), leaving `2026-12-08` absent in `weather_daily`.

---

## 4. Scientific Verification of Soil Calculations, Hydraulics, Stress & Risks

Verified directly against [tasks/soil.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/soil.py), [soil_intelligence.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_intelligence.py), and Field 43 DB rows (`source=soilgrids`, `250 m`):

| Parameter | Implemented Formula / Source | Live Field 43 Output | Scientific Assessment |
| :--- | :--- | :--- | :--- |
| **Texture & pH** | USDA triangle normalization (`_classify_texture`); thickness-weighted pH (`thickness / 200.0`) | `clay loam` (`35–37.6%` clay), `avg_ph = 7.31` (`7.1–7.4`) | Texture classification & `avg_ph` weighting are mathematically sound; note `dominant_texture` uses unweighted mode across the 6 unequal depth bins. |
| **Ksat, FC, WP, AWC** | Rosetta v3 (`Model 3`: `sand, silt, clay, bd`) → van Genuchten at `33 kPa` & `1500 kPa`; `AWC = Σ(FC - WP)*dz*0.1` (`0–100 cm`) | `0–5 cm`: `FC=32.43%`, `WP=17.04%`, `Ksat=13.54 cm/day`; `rootzone_awc_mm = 142.4 mm` | Sound pedotransfer basis, **but** (1) `AWC` does **not** discount coarse fragments (`cfvo = 10.5–17.3%`, overestimating AWC by ~12–14%), (2) Rosetta v3 ignores SOC & Indian Vertisol/Alfisol mineralogy, and (3) `_classify_drainage()` averages `Ksat` arithmetically across unequal depth layers rather than using a limiting-layer or thickness-weighted harmonic mean. |
| **SOC Stock (`t C/ha`)** | `Σ SOC_g_kg × BD_kg_dm3 × thickness_cm × (1 - cfvo/100) × 0.01` ([soil.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/soil.py#L953)) | `topsoil (0–30 cm) = 5.7 t/ha`, `total (0–200 cm) = 18.17 t/ha` | **CRITICAL `10×` UNIT BUG:** Since $1\text{ ha}\cdot 1\text{ cm} = 100\text{ m}^3$ and $\text{SOC}\ (\text{g/kg}) = 10^{-3}\text{ kg/kg}$, the correct multiplier is **$100 \times 10^{-3} = \mathbf{0.1}$**, NOT `0.01`. True values from SoilGrids inputs are **`57.0 t/ha` (0–30 cm)** and **`181.7 t/ha` (0–200 cm)**. |
| **SOC Saturation & Potential** | Hassink `4.09 + 0.37 * mean_clay%`, climate factor (`0.6` for `tropical_arid`), `* 1.3 * 30 * 0.01 / 0.6` ([soil_intelligence.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_intelligence.py#L1948-L1968)) | `estimated_soc_saturation = 6.8 t/ha`, `saturation_pct = 100.0%` | Multiple errors: (1) repeats the `* 0.01` vs `* 0.1` `10×` bug (`6.8` vs `68.2 t/ha`), (2) Hassink (1997) uses `% < 20 µm` (clay + fine silt), not clay alone, (3) compares `0–200 cm` stock (`18.17`) against a topsoil-derived `0.6` ratio (topsoil is only `31.4%` in Field 43), guaranteeing `100%` clamping. |
| **Nutrient Context** | Multi-factor additive buckets (`CEC`, `sand/clay`, `SOC`, `pH`, `leaching_risk`) | `nutrient_retentive`, `confidence: 1.0` | Strictly qualitative planning heuristic (explicitly disclaims it is not a fertilizer plan). Ignores SoilGrids uncertainty & P/K availability. |
| **Weather × Soil Drought Stress** | Step 1 checks `wb < -awc`; Step 2 checks `drought_index < -1.5` | `status: drought_stress`, `severity: 0.6`, `AWC=142.4`, `wb=-62.27` | **Logically contradictory:** `|-62.27| < 142.4`, so Step 1 leaves `optimal`; Step 2 sees inflated `drought_index = -14.5` (`< -1.5`), switches `status` to `drought_stress`, and renders `"Dry stress - water deficit exceeds rootzone capacity"`. |
| **Soil Risk Scores (0–1)** | Heuristic weighted linear formulas (`acidification=0.0`, `compaction=0.401`, `leaching=0.295`, `rooting=0.37`, `waterlogging=0.46`) | All 5 populated on `soil_field_summary` | Uncalibrated relative indices (`[0, 1]`), useful only for relative screening; several averages are unweighted across the 6 unequal depths. |
| **Soil Alerts Pipeline** | `evaluate_soil_alerts()` → `tasks/soil.py` DB insert | **0 soil alerts ever written** | **Bug in [soil.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/soil.py#L1312-L1319):** accesses `candidate.rule_params`, `trigger_value`, `threshold`, `layer_depth` which do not exist on `SoilAlertCandidate` (`soil_context` only), raising `AttributeError` caught silently on line 1329. |

---

## 5. Contradiction Explained: "Low Confidence" Soil Quality vs. `100%` Nutrient Retention & SOC Saturation

These three percentages measure unrelated quantities using overloaded labels:

1. **Soil Data Quality = `0.0` ("Low confidence"):**  
   Computed in [soil.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/soil.py#L962-L990) from SoilGrids' **90% prediction interval width** across `(sand, clay, ph, soc)` and 6 depths:
   $$\text{quality} = \max\!\left(0,\; \min\!\left(1,\; 1 - \frac{\overline{(Q_{95} - Q_{05}) / \text{mean}}}{1.5}\right)\right)$$
   On Field 43, SoilGrids 250 m intervals are wide (`clay`: `2.8%–81.6%`, relative spread `2.38`; `soc`: `3.0–70.8 g/kg`, `2.37`; `sand`: `7.3%–74.0%`, `1.76`), so the mean relative spread exceeds `1.5` and clamps to **`0.0`**.
2. **Nutrient Retention Confidence = `100%` (`1.0`):**  
   Computed in [soil_intelligence.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_intelligence.py#L1791-L1797) as **`scores[winner] / max(sum(scores), 0.01)`**. On Field 43: `retain_score = 0.35 (High CEC 29.2) + 0.25 (High clay 36%) = 0.60`, while `loss_score = 0.0` and `responsive_score = 0.0` (because `pH 7.31` is neutral and `SOC 12.3 g/kg` falls in `[10, 25]`). Thus `0.60 / 0.60 = 1.0`. It measures **rule-tie certainty**, completely ignoring SoilGrids input error (`data_quality_score=0.0`).
3. **SOC Saturation = `100.0%`:**  
   Caused by comparing `total_soc_stock_t_ha` (`0–200 cm`, `18.17`) against a `0.01`-bugged Hassink topsoil projection (`6.8 t/ha`), yielding `18.17 / 6.8 = 267%`, clamped to `100.0%`.

---

## 6. Sampling Zone Calculation Issue ("pH varies by 4.4 units")

Verified directly in [soil_intelligence.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_intelligence.py#L1295-L1388):

- Field 43's **actual SoilGrids depth-mean pH** only ranges from **`7.1` (`0–30 cm`) to `7.4` (`100–200 cm`)** (`0.3` units), clay ranges from **`33.1%` to `37.6%`** (`4.5%` range), and topsoil vs. subsoil SOC differs by `11.9 g/kg`.
- However, lines **1302–1315** overwrite those cross-depth ranges with **`max(depth_variability, Q95 - Q05)`** using the 0–5 cm prediction uncertainty bounds:
  - `ph`: `max(0.3, 9.2 - 4.8) = 4.4` → emitted as `"pH varies by 4.4 units across depth - check liming needs"`
  - `clay`: `max(4.5, 81.6 - 2.8) = 78.8` → emitted as `"High clay variation (79% range across depths)"`
  - `soc`: `max(11.9, 70.8 - 3.0) = 67.8` → emitted as `"High SOC variation (67.8 g/kg difference)"`
- **Scientific Defect:** `Q95 - Q05` is the **model prediction uncertainty at a single 250 m × 250 m SoilGrids pixel**, NOT vertical horizon differentiation nor within-field spatial heterogeneity. Moreover, the 4 non-centroid sampling coordinates (`[lon ± 0.001°, lat ± 0.001°]`) are arbitrary geometric diamond offsets around the centroid with zero spatial soil, elevation, or NDVI-zone basis, and can land outside narrow or irregular field polygons.

---

## 7. Crop Suitability Scoring Methodology & Indian Agricultural Applicability

Verified in [soil_intelligence.py](file:///c:/OpenFarm/OpenFarm/services/api/app/core/soil_intelligence.py#L1445-L1698) (`68` crops in `CROP_PROFILES`):

$$\text{Score} = 100 \times \left(0.40 \cdot S_{\text{soil}} + 0.25 \cdot S_{\text{water}} + 0.20 \cdot S_{\text{climate}} + 0.15 \cdot S_{\text{stress}}\right)$$

Each pillar applies multiplicative penalty factors from static thresholds (`ph_min/max`, `min_awc_mm`, `preferred_textures`, `drainage_tolerance`, `min_soc_g_kg`, `min/max_clay_pct`, `min_cec`, `min/max_annual_rainfall_mm`, `min/max_temp_c`, `drought_tolerance`, `flood_tolerance`).

**Live Field 43 Output (`27.54°C` annual mean, `14.3–41.5°C`, `577.1 mm/yr`, `clay loam`, `pH 7.31`):**
1. **Olive — `93.9` (excellent)**
2. **Sorghum — `93.2` (excellent)**
3. **Sunflower — `89.4` (excellent)**
4. **Chickpea — `86.4` (excellent)**
5. **Alfalfa / Lucerne — `86.4` (excellent)**
6. **Corn / Maize — `82.4` (excellent)**
7. **Wheat — `81.4` (excellent)** (`limiting_factors: ["Extreme heat 42°C risks heat stress"]`)
8. **Okra — `81.1` (excellent)**, 9. **Barley — `80.9`**, 10. **Lentil — `80.9`**

**Why This Methodology Fails for Indian Agronomy:**
- **No Kharif / Rabi / Zaid Cropping Seasons:** Compares crops against 365-day annual totals and annual mean temperature (`27.54°C`), rather than seasonal windows (e.g., Nov–Mar Rabi temperatures in Chittoor vs Jun–Oct southwest/northeast monsoon rainfall).
- **Ignores Vernalization / Chill & Photoperiod:** **Olive** scores `#1 (93.9)` and **Wheat/Barley** score `excellent (>80)` in `13.63°N` tropical Andhra Pradesh because `min_temp_c=10°C` / `5°C` and `max_temp_c=38°C` only check mean annual temperature (`27.54°C`), ignoring olive winter chill requirements and tropical heat sterility during grain filling.
- **No Irrigation Awareness:** Paddy **Rice** (`min_annual_rainfall_mm=1200`) is heavily penalized at `577 mm` rainfall despite widespread tank/borewell/canal irrigation in Andhra Pradesh.
- **Missing Salinity (`EC`), Sodicity (`ESP`), & Soil Depth:** Critical constraints for Deccan/Indian semi-arid soils (calcareousness, hardpans, alkalinity/salinity) are absent.
- **Unscaled `drought_index` Coupling:** Uses `drought_severity = min(1.0, abs(-14.53)/3.0) = 1.0`, saturating drought vulnerability even in normal dry-season weather.

---

## 8. Support for Multimodal Sensors, Ground Data, NPK, Disease & Custom ML

| Capability Requested for AgriFusion | Present Status | Exact Codebase Evidence |
| :--- | :---: | :--- |
| **Sentinel-1 SAR** | **Not Supported** | Hardcoded `sentinel-2-l2a` optical collection only ([pipeline.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/pipeline.py#L39), [detection.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/detection.py#L51)). No VV/VH backscatter, GRD/RTC STAC search, or speckle filtering. |
| **Landsat 8 / 9** | **Not Supported** | No Landsat STAC collection, thermal bands (`B10/ST`), or S2–Landsat harmonization. |
| **Measured Field Soil Datasets** (Lab / Soil Health Cards) | **Not Supported** | `soil_profiles.source` accepts only `"soilgrids"` or `"polaris"`. No CSV/lab JSON ingestion API or upload UI exists (only GeoJSON field boundaries via `POST /fields/import`). |
| **Phosphorus (P), Potassium (K) & Micronutrients** | **Not Supported** | `soil_layers` schema ([tables.py](file:///c:/OpenFarm/OpenFarm/services/api/app/models/tables.py#L547-L609)) has Total Nitrogen (`nitrogen_g_kg`) only; **zero columns, UI cards, or providers for P, K, S, Zn, B, Fe, or EC**. |
| **Crop Disease Detection** | **Not Supported** | Alerts only flag statistical index drops (`"Investigate crop stress"`). `scouting_observations` supports manual user notes & S3 photo uploads (`POST /uploads/presign`), with **no vision/disease classifier**. |
| **Custom ML Model Integration** | **Infrastructure Ready / Hardcoded to FTW** | Separate `ml` Celery queue + `ml-processor` image (`PyTorch 2.6.0 CPU`, `torchgeo`, `kornia`, `timm`) + MinIO checkpoint cache exists ([Dockerfile.ml](file:///c:/OpenFarm/OpenFarm/services/api/Dockerfile.ml), [detection.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/detection.py)), but currently accepts only FTW bi-temporal boundary segmentation. No model registry, tabular/time-series fusion service, or dataset exporter exists. |

---

## 9. Reusable Architecture & Components for AgriFusion

OpenFarm's separation of concerns makes its core platform infrastructure highly reusable:

- **Database & Spatial Schema ([tables.py](file:///c:/OpenFarm/OpenFarm/services/api/app/models/tables.py), 14 Alembic migrations):**
  - Multi-tenant RBAC (`users`, `orgs`, `org_members`, `invites`, `audit_events`), spatial `farms` & `fields` (`PostGIS MULTIPOLYGON EPSG:4326`, area in `EPSG:6933`), provenance-tracked `raster_layers` + `field_stats`, `weather_daily`, `soil_profiles` + `soil_layers` + `soil_field_summary`, `alerts`, `scouting_observations`, `detected_boundaries`, `jobs` (JSONB step progress), `share_links`.
- **Registry-Driven EO Pipeline ([indices.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/indices.py), [pipeline.py](file:///c:/OpenFarm/OpenFarm/services/api/app/tasks/pipeline.py)):**
  - Plugging in new indices (e.g., `NDRE`, `GNDVI`, `MSAVI`, `LSWI` using `B05`/`B11`) or new STAC collections requires adding `IndexDef` entries + resolving Element84 scaling.
- **COG + JWT-Protected TiTiler Serving ([services/tiler/app.py](file:///c:/OpenFarm/OpenFarm/services/tiler/app.py), [routers/monitoring.py](file:///c:/OpenFarm/OpenFarm/services/api/app/routers/monitoring.py)):**
  - Production-ready `/vsis3/` streaming from MinIO/Silo through JWT-authenticated `WebMercatorQuad` tiles directly into MapLibre GL.
- **Celery Queue Isolation ([worker.py](file:///c:/OpenFarm/OpenFarm/services/api/app/worker.py)):**
  - Clean split between lightweight `default,celery` workers (`worker_prefetch_multiplier=1`) and heavy PyTorch `ml` workers (`ml-processor`), plus Celery Beat cron scheduling.
- **Next.js 14 Frontend Building Blocks (`apps/web/src/`):**
  - Reusable MapLibre GL draw/overlay maps (`components/map/`), ECharts wrappers (`components/charts/`), i18n (`next-intl`), NextAuth Google OAuth + API HS256 JWT minting (`api/auth/token`), and typed REST client (`lib/api.ts`).

---

## 10. Open-Source Licensing & Academic Reuse Requirements

| Component / Dataset | License | Academic Research Reuse Requirements (AgriFusion) |
| :--- | :--- | :--- |
| **OpenFarm Codebase** ([LICENSE](file:///c:/OpenFarm/OpenFarm/LICENSE)) | **BSD 3-Clause** | Very permissive: retain copyright notice, license text, and disclaimer in redistributions; **do not use "OpenFarm Contributors"** to endorse derived work without permission. No copyleft obligation. |
| **Backend & ML Python Stack** | MIT / BSD (`FastAPI`, `PyTorch`, `torchgeo`, `rasterio`, `shapely`) + **LGPLv3 (`psycopg2-binary`)** | Permissive; keep `psycopg2-binary` dynamically linked as an unmodified dependency (no source disclosure required for your Python code). |
| **Frontend & Tiler Stack** | MIT (`Next.js`, `React`) / BSD-3 (`MapLibre GL`) / Apache-2.0 (`ECharts`, `TiTiler`) | Permissive attribution/notice retention. |
| **Container Runtime Stack** | **GPLv2+** (`PostGIS`), **AGPLv3** (`pgsty/silo`, Open-Meteo server) | Using unmodified `PostGIS`/`Silo` containers as separate infrastructure services via SQL/S3 APIs is permitted; **if modifying `pgsty/silo` source code and serving over a network, AGPLv3 source disclosure applies**. |
| **FTW Weights (`prue_efnetb5_ccby`)** | **CC BY 4.0** (code MIT) | Free for research & commercial use with **citation/attribution** to Fields of The World. |
| **ISRIC SoilGrids & Open-Meteo Data** | **CC BY 4.0** | Free for **public academic research**; **mandatory attribution** (ISRIC SoilGrids; visible *"Weather data by Open-Meteo.com"* link/credit). **Note:** Open-Meteo free public API prohibits commercial/for-profit deployment (`≤10,000` req/day limit). |
| **Copernicus Sentinel-2 & POLARIS** | Copernicus Open License / Public Open Data | Free and open; cite ESA Copernicus Sentinel-2 data ("Contains modified Copernicus Sentinel data [year]"). |

---

## 11. Concrete Recommendations for AgriFusion Integration

1. **Fix Immediate Scientific Bugs Before Downstream Modeling:**
   - **Sentinel-2 BOA Scaling:** On `earth-search` `sentinel-2-l2a` COGs, detect already-harmonized pixels (or treat `offset = 0.0` when `earthsearch:boa_offset_applied` is set / visible-band median `< 1000` or verify against ESA baseline behavior cleanly) and reprocess all pre-fix & double-offset COGs (`2024–2026`).
   - **GDD & Drought Index:** Fix `_compute_summary()` to return `SUM(gdd_daily)` over `[start_date, end_date]`, reset `cumulative_gdd` cleanly on full re-backfills, and fix `drought_index` with proper $\sqrt{N}$ / multi-year climatology (or standardized PET balance).
   - **SOC Stock & Saturation (`10×` Error):** Change `* 0.01` → `* 0.1` in both `tasks/soil.py` and `soil_intelligence.py`, apply depth-matched Hassink `<20 µm` logic (`0–30 cm` vs `0–30 cm`), and deduct coarse fragments (`1 - cfvo/100`) from AWC.
   - **Sampling Zones & Soil Alerts:** Separate physical cross-depth differences from `Q95 - Q05` uncertainty labels; fix `SoilAlertCandidate` attribute mismatch in `tasks/soil.py`.
2. **Add Ground-Truth Ingestion & Soil Health Card Schema:**
   - Extend `soil_profiles` with `source = "lab_measured"` (plus `available_n_kg_ha`, `available_p_kg_ha`, `available_k_kg_ha`, `ec_ds_m`, `oc_pct`, micronutrients `zn/b/fe/s`) so AgriFusion can fuse sparse lab measurements with 250 m SoilGrids priors and validate models against real Andhra Pradesh field samples.
3. **Add Sentinel-1 SAR & SWIR Indices for Monsoon Coverage:**
   - Because optical Sentinel-2 had **zero clear scenes (`<20%` cloud)** between `2026-10-04` and `2026-12-08` over Field 43 during Northeast Monsoon, add a STAC/Planetary Computer **Sentinel-1 RTC (`VV/VH`, RVI)** adapter to `tasks/pipeline.py` plus **B11/B12 Gao NDWI/NDMI & B05/B06 Red-Edge (`NDRE`)** to `INDEX_REGISTRY`.
4. **Replace Heuristic Suitability with Crop-Calendar & ICAR/FAO EcoCrop Models:**
   - Filter evaluation by Indian seasons (**Kharif**, **Rabi**, **Zaid**), include **irrigated vs. rainfed** water rules, temperature phenology (GDD + heat stress at anthesis), and crop-specific base temperatures instead of fixed `10°C` GDD and annual means.
5. **Leverage `ml-processor` as a Model Registry for AgriFusion:**
   - Generalize the `ml` queue beyond FTW to host fusion models (e.g., S1+S2+ERA5+SoilGrids yield/stress/nutrient estimators and mobile leaf-disease inference attached to `scouting_observations.photo_uri`) while keeping explicit uncertainty propagation (`model_type`, `version`, `epistemic_uncertainty`, and calibration domain metadata) in `provenance_json`.
