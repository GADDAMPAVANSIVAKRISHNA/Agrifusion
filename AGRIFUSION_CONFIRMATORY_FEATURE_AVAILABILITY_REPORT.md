# AgriFusion Confirmatory Satellite & Environmental Feature Availability Report

- **GEE Project & Asset Verification (`agrifusion-513805`):** Non-destructive metadata audit (`task-4191`) verified valid local credentials (zero secrets exposed) and live asset accessibility across all `7` Phase 5 training extraction collections:
  1. `COPERNICUS/S1_GRD_FLOAT` (`sigma0`, `20 m` point buffer, `45d` lookback, VV/VH/RVI & sequence stats)
  2. `COPERNICUS/S2_SR_HARMONIZED` (`20 m` point buffer, SCL cloud mask `(0, 1, 3, 8, 9, 10)`, `45d` lookback, `10` bands + `9` indices + sequences)
  3. `LANDSAT/LC08/C02/T1_L2` & `LANDSAT/LC09/C02/T1_L2` (`30 m` buffer, `60d` lookback, C2 scale/offset + `ls_lst_c_usable` cross-weather quarantine rule)
  4. `ECMWF/ERA5_LAND/DAILY_AGGR` & `Open-Meteo Archive API` (`0.1°` daily `7/14/30/60/90d` windows, HTTP `200` confirmed on `2022-10-14..2024-07-24`)
  5. `COPERNICUS/DEM/GLO30_2024_1` (`30 m`, `['DEM','EDM','FLM','HEM','WBM']`) & `MERIT/Hydro/v1_0_1` (`['elv','dir','wth','wat','upa','upg','hnd','viswth']`)
- **Bulk Extraction Status in Step 1:** **NOT EXECUTED** (`0` bulk satellite jobs run; zero paid cloud compute incurred).

## Schema Compatibility Across Frozen Step 8 Models

| Model Group | Predictor Contract Required | Metadata Availability Across `948` Sites | Step 2 Operational Risk / Requirement |
| :--- | :--- | :---: | :--- |
| **`S6_D01_oc_pct_clean`, `S5_A10_random_forest_oc_pct_clean`, `S6_D01_ph_clean`** | `44` static Wx+Ter tabular schema (`0` satellite sequences) | **`100%` (`948`)** | Must extract using **exact Phase 5 archive `weather_features`/GEE `ERA5-Land` + `MERIT Hydro` TWI pipeline** (NOT live `weather.py` IFS or `3x3 km` D8 TWI proxy). |
| **`S4_opt_xgboost_ph_clean`, `S1_ridge_oc_pct_clean`** | `126` full tabular predictors (`AGRIFUSION_FINAL_PREDICTOR_SCHEMA.json`) | **`100%` metadata (`948`)** *(subject to clear-sky optical/orbit yield in Step 2)* | Must extract unsmoothed GEE `sigma0` SAR, all `33` S2 cols, `25` LS cols + `ls_lst_c_usable`, `34` ERA5 cols, `10` MERIT/DEM cols via frozen `batch_extractor.py`. |
| **`S7_M03`, `S7_M05`, `S6_D05_moddrop15_ph_clean`** | Variable-length sequences (`AGRIFUSION_TEMPORAL_MODEL_INPUT_SCHEMA.json`) + `44` Wx+Ter static | **`100%` metadata (`948`)** *(moddrop variants tolerate missing satellite streams in Step 3)* | Must pack chronological `[time_offset_days, channels]` JSON arrays (`45d` S1/S2, `60d` LS) normalized exclusively against frozen training stats inside each model's `preprocessor_meta.json`. |
