# Data Availability & Operational Reference-Date Policy

Module: `agrifusion_feature_adapter/validators.py`.

| Modality | Earliest Date | Lookback | Typical Lag | Revisit / Grid |
|---|---|---:|---:|---|
| Sentinel-1 (`S1_GRD_FLOAT`) | `2014-10-03` | `45d` | `~2d` | `6–12d` |
| Sentinel-2 (`S2_SR_HARMONIZED`) | `2017-03-28` | `45d` | `~3d` | `5d` (cloud-dependent) |
| Landsat 8/9 (`C2 T1_L2`) | `2013-04-11` | `60d` | `~10d` | `8d` combined |
| ERA5-Land (`DAILY_AGGR`) | `1950-01-02` | `90d` | `~5–7d` | Daily (~11.1 km) |
| Terrain (`GLO30` + `MERIT Hydro`) | Static | `0d` | `0d` | Static (30 m / ~90 m) |

- **Earliest All-5 Valid Reference Date:** `2017-05-12` (`S2 2017-03-28 + 45d`).
- **Status Codes Returned (8):** `READY_FOR_FEATURE_VALIDATION`, `INCOMPLETE_HISTORY`, `WEATHER_NOT_AVAILABLE`, `SATELLITE_NOT_AVAILABLE`, `UNSUPPORTED_REFERENCE_DATE`, `SOURCE_ERROR`, `AUTHENTICATION_REQUIRED`, `QUALITY_CHECK_FAILED`.
- **Two Reference Modes:** `legacy_research` matches frozen Phase 5–7 inclusive windows; `operational_strict` blocks dates within the ~7d ERA5-Land archive lag (returning `WEATHER_NOT_AVAILABLE` instead of mixing forecasts) and excludes Day-0. `operational_strict` is **unapproved for live model serving until evaluated**.
- **Cache Expiration:** Raw ERA5/satellite caches keyed by SHA-256 of `(source_id, adapter_version, config_hash, ref_date, spatial_spec, processing_method, schema_version, location_hash)`; historical dates immutable unless collection reprocessed.
