# Historical Weather Feature Adapter Report (`34` Predictors)

- **Authoritative Training Source:** GEE `ECMWF/ERA5_LAND/DAILY_AGGR` (~0.1°, 11,132 m scale, 25 km coastal fallback), `7/14/30/60/90`-day windows + 6 deterministic window differences.
- **Cached Raw-Daily Parity (L2, `n=160`):** **`34/34` `CACHED_NUMERICAL_PARITY`** — genuinely re-aggregated from **raw daily** ERA5-Land rows in `agrifusion_era5_cache.sqlite` (read-only).
- **Fresh GEE Parity (L3, `n=20` across `18` states):** **`34/34` `FRESH_EXTRACTION_PARITY`** (`max_abs_diff = 0.0`).
- **Two Reference-Date Modes:**
  1. `legacy_research`: `[ref - (W - 1), ref]` inclusive — exact match to frozen Phase 5–7 training.
  2. `operational_strict`: `[ref - W, ref - 1]`, requires `ref <= latest_verified_archive_date` (~5–7d lag), zero forecast mixing — **unapproved for live model serving until evaluated**. Observed 30d mean temp shift across `n=160` fixtures: mean `|Δ| = 0.0948°C`, max `|Δ| = 0.287°C`.

## Resolution of the `-0.900 mm/day` ET0 Discrepancy (`75,073` Paired Days, `830` Grid Cells)

Full read-only comparison of `agrifusion_era5_cache.sqlite` vs `om_weather_cache.sqlite` (zero network requests, zero arbitrary offsets):

| Variable | n | GEE − OM Bias | OM − GEE Bias | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| **`et0_fao_mm` (mm/day)** | `75,073` | **`-0.9001`** | **`+0.9001`** | `0.9728` | `1.214` |
| `wind_speed_10m_max` (km/h) | `75,073` | `-4.3099` | `+4.3099` | `4.7268` | `5.7963` |
| `relative_humidity_mean` (%) | `75,073` | `-4.6879` | `+4.6879` | `5.9943` | `7.6457` |
| `temperature_2m_mean` (°C) | `75,073` | `-0.0674` | `+0.0674` | `0.7726` | `1.1128` |
| `vapor_pressure_deficit` (kPa) | `75,073` | `+0.0792` | `-0.0792` | `0.1977` | `0.266` |
| `soil_moisture_0_7cm` (m³/m³) | `75,073` | `-0.0062` | `+0.0062` | `0.034` | `0.0506` |
| `shortwave_radiation_sum` (MJ/m²) | `75,073` | `+0.2924` | `-0.2924` | `1.6742` | `2.3354` |
| `precipitation_sum` (mm) | `75,073` | `+0.0042` | `-0.0042` | `1.5586` | `5.3797` |

- **Mean ET0:** GEE = `3.9987 mm/day` vs Open-Meteo = `4.8989 mm/day`.
- **Sign Clarification:** Step 1's `-0.900 mm/day` equals **`GEE − Open-Meteo`** (`Open-Meteo` reports *higher* ET0 than GEE, NOT lower).
- **Seasonal Breakdown (`OM − GEE`):** Kharif `+0.6367` (`n=14882`), Rabi `+0.8761` (`n=40724`), Zaid `+1.1517` (`n=19467`).
- **Decision:** Keep direct GEE `ECMWF/ERA5_LAND/DAILY_AGGR` in the adapter with **zero arbitrary offset**. Never read `public.weather_daily` (IFS depth aliasing).
