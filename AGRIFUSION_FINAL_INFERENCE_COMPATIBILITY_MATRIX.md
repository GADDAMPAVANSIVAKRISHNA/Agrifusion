# AgriFusion Final Training-to-Inference Compatibility Matrix

This matrix audits exact sensor, physical unit, preprocessing, and spatial support alignment between the Phase 5 batch training feature extractor (`services/api/app/core/batch_extractor.py`) and live OpenFarm field pipelines (`sar_processing.py`, `landsat_processing.py`, `terrain_features.py`, `weather_features.py`, `tasks/pipeline.py`, `tasks/weather.py`).

## 1. Modality Alignment Summary

| Modality | Training Convention (`10,000`-Row Set) | Live OpenFarm Pipeline | Verification Status | Exact Engineering Adapter Needed |
| :--- | :--- | :--- | :--- | :--- |
| **Historical Weather** | GEE `ECMWF/ERA5_LAND/DAILY_AGGR` (`0.1°`, `0-7/7-28/28-100 cm`, `7/14/30/60/90d`, FAO ET0) | `weather_features.py` uses `open_meteo_era5_land_archive` (Temp `-0.067°C`, VPD `+0.079 kPa`); **HAZARD:** `tasks/weather.py` aliases IFS `0-1 cm` | **Requires Feature Alignment** (`weather_features.py` path + ET0 `-0.900 mm/day` calibration guard) | Route inference exclusively through `weather_features.py`; never query `weather_daily` table directly; calibrate or adjust ET0 bias. |
| **Terrain** | GEE `COPERNICUS/DEM/GLO30` (`30 m`) + global **`MERIT/Hydro/v1_0_1`** TWI (`~90 m`) | `terrain_features.py` uses Element84 `cop-dem-glo-30` + local **`3x3 km` D8 Priority-Flood TWI proxy** (NO MERIT Hydro) | **Partial Compatibility** (Slope/Elev/Aspect/TRI match; **TWI proxy diverges**) | Serve `MERIT Hydro` raster tile/COG or retrain/calibrate `ter_twi_mean` using identical `3x3 km` D8 algorithm before live serving. |
| **Sentinel-2 Optical** | GEE `S2_SR_HARMONIZED`, `20 m` point buffer, `10` bands (`B2..B12`) + `9` indices (`NDVI, EVI, SAVI, NDWI, NDMI, NDRE1, NDRE2, CI_rededge, BSI`) + `45d` stats (`33` cols) + seq | Element84 `sentinel-2-l2a` STAC, polygon zonal mean, stores **only `5` COG indices** (`NDVI, EVI, SAVI, NDWI, NDMI`) | **Blocked (Missing Columns & Support Mismatch)** | Extend S2 worker to compute zonal means of `B2..B12`, `NDRE1/2`, `CI_rededge`, `BSI`, and `45d` sequence array. |
| **Landsat 8 & 9** | GEE `LC08/LC09 C2 L2`, `30 m` point buffer, `60d` seq, `ls_lst_c_usable` cross-weather quarantine rule | Planetary Computer `landsat-c2-l2`, polygon zonal mean (`Field 11 = 0.98 ha` has ~1 TIRS pixel), no `ls_lst_c_usable` rule | **Blocked (Missing Sequence & Thermal Outlier Rule)** | Add `ls_lst_c_usable` air-temp anomaly filter and persist `60d` `(lst_c, ndvi)` chronological tuples. |
| **Sentinel-1 SAR** | GEE `COPERNICUS/S1_GRD_FLOAT` unsmoothed **`sigma0`** (`20 m` point buffer, `24` features + `45d` seq) | Planetary Computer RTC **`gamma0`** terrain-flattened + **`3x3` Lee speckle filter (ENL=4.4)** across polygon | **CRITICAL RADIOMETRIC BLOCKER** | Do NOT mix `gamma0` into `sigma0` encoders. Either deploy SAR-free `S5_A12_xgboost` / Weather+Terrain `S5_A10/S6_D01`, query GEE `sigma0`, or retrain specifically on `gamma0`. |

## 2. Deployment Compatibility Tier Classification of Step 8 Registry Selections

| Selected Role | Model ID | Predictors | Compatibility Class | Earliest Viable Phase 7 Integration Path |
| :--- | :--- | :--- | :--- | :--- |
| **`recommended_soil_oc_model`** | `S6_D01_oc_pct_clean` | `44` static Wx+Ter | **Tier A (Fastest Adapter Path)** | Route via `weather_features.py` + `MERIT Hydro` TWI (`0` satellite blockers). |
| **`recommended_unbiased_oc_tree`** | `S5_A10_random_forest_oc_pct_clean` | `44` static Wx+Ter | **Tier A (Fastest Adapter Path)** | Same (`0` satellite blockers). Ideal unbiased companion to `S6_D01`. |
| **`recommended_lightweight_baseline_ph`** | `S6_D01_ph_clean` | `44` static Wx+Ter | **Tier A (Fastest Adapter Path)** | Same (`37 KB`, `0.003 ms/sample`). |
| **SAR-Free pH Companion** | `S5_A12_xgboost_ph_clean` | `102` (S2+LS+Wx+Ter) | **Tier B (Optical + Adapter Path)** | Add S2 band/red-edge/BSI zonal stats + Landsat thermal rule + Tier A alignment (bypasses SAR `sigma0` blocker cleanly!). |
| **`recommended_soil_ph_model`** | `S4_opt_xgboost_ph_clean` | `126` full multimodal | **Tier C (Full Multimodal Blocker)** | Requires Tier B + GEE `sigma0` `20 m` S1 extraction (or `gamma0` retraining). |
| **`recommended_unified_multitask_model`** | `S7_M03` | Sequences + `44` Wx+Ter | **Tier D (Temporal Sequence Blocker)** | Requires Tier C + chronological pre-reference sequence store (`S1`, `S2`, `Landsat` lookbacks) + `preprocessor_meta.json` parity. |
| **`recommended_missing_modality_fallback_multitask`** | `S7_M05` | Sequences + `44` Wx+Ter (`p=0.15`) | **Tier D (Temporal Sequence Blocker)** | Can run safely with empty satellite masks once static `44` Wx+Ter alignment matches; full benefit requires aligned sequences. |
