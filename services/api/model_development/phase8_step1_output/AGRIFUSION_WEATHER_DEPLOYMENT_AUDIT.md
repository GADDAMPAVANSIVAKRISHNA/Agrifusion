# Historical Weather Deployment Compatibility Audit (`34` Predictors)

- **Training Source:** GEE `ECMWF/ERA5_LAND/DAILY_AGGR` (`0.1°`, ~11.1 km), `7/14/30/60/90d` windows, soil moisture depths `0–7 / 7–28 / 28–100 cm`, FAO-56 ET0, VPD, GDD.
- **Live Paths (CRITICAL HAZARD):**
  - **SAFE archive path:** `services/api/app/core/weather_features.py` (`open_meteo_era5_land_archive`) — verified vs GEE on `75,073` paired days: Temp bias `-0.067°C`, VPD `+0.079 kPa`, Soil Moisture `-0.0062 m³/m³`.
  - **UNSAFE daily table:** `tasks/weather.py` → `public.weather_daily` mixes IFS forecast hourly depths (`0–1, 1–3, 3–9, 9–27, 27–81 cm`) and aliases `0–7 cm` into `soil_moisture_0_1cm`! **Never read `weather_daily` for model inference.**
- **ET0 Bias (`SOURCE_MISMATCH`):** Open-Meteo FAO-56 ET0 shows systematic **`-0.900 mm/day` bias (`MAE 0.973 mm/day`)** vs GEE ERA5-Land. Do **not** apply arbitrary correction constants; resolve via direct GEE ET0 or retraining.
- **Archive Latency:** ERA5-Land archive lags **~5–7 days** behind real time; supported `reference_date` must satisfy `reference_date <= latest_verified_archive_date`.
