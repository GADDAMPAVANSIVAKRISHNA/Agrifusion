# AgriFusion Temporal Provenance Report (Phase 5 — Step 1)

**Audit date:** 2026-12-10  
**Resolved schema / dataset:** `agrifusion_phase5_pilot_v0.2.0.parquet` (`schema_version = 1.1.0`)

## 1. Gap Identified in Phase 4

In Phase 4 (`v0.1.0`, `116` columns), `weather_features.aggregate_weather_window` filtered out `is_forecast=True`, `obs_date > date.today()`, and `obs_date > reference_date` inside the extractor runtime, **but**:

1. `aggregate_weather_window` and `compute_multi_window_features` did not emit actual observed min/max dates (`earliest_obs_date`, `latest_obs_date`), coverage percentage, excluded future/forecast row counts, or explicit validation status flags.
2. `pilot_batch.flatten_pilot_record` did not persist **any** weather date/window provenance columns to the Parquet table, preventing post-hoc verification of weather temporal cutoffs directly from the saved Parquet file.

## 2. Temporal Provenance Resolution

### 2.1 Code & Schema Enhancements

Updated [`weather_features.py`](file:///c:/OpenFarm/OpenFarm/services/api/app/core/weather_features.py) (`aggregate_weather_window`, `compute_multi_window_features`) and [`pilot_batch.py`](file:///c:/OpenFarm/OpenFarm/services/api/app/core/pilot_batch.py) (`flatten_pilot_record`, `summarize_pilot_rows`) to compute and persist **20 retained weather provenance fields** (`schema v1.1.0`, expanding the table cleanly from `116` to `136` columns while preserving `v0.1.0` untouched):

| Provenance Column(s) | Type | Purpose & Guard Invariant |
|---|---|---|
| `wx_reference_date` | string (ISO date) | Soil sampling reference cutoff date passed to the archive fetcher. |
| `wx_source` | string | Explicitly records `open_meteo_era5_land_archive` (~11.1 km reanalysis, not station gauge). |
| `wx_earliest_obs_date`, `wx_latest_obs_date` | string (ISO date) | Actual min/max daily date retained across all weather windows; audited against `sampling_date`. |
| `wx_30d_window_start_date`, `wx_30d_window_end_date` | string (ISO date) | Nominal `[ref_date - 29d, ref_date]` trailing bounds. |
| `wx_30d_earliest_obs_date`, `wx_30d_latest_obs_date` | string (ISO date) | Actual min/max daily date inside the 30-day window. |
| `wx_30d_valid_obs_count`, `wx_30d_expected_obs_count`, `wx_30d_coverage_pct` | int32 / float64 | Valid historical daily rows vs `30` expected days (`%`). |
| `wx_90d_window_start_date`, `wx_90d_window_end_date` | string (ISO date) | Nominal `[ref_date - 89d, ref_date]` trailing bounds. |
| `wx_90d_earliest_obs_date`, `wx_90d_latest_obs_date` | string (ISO date) | Actual min/max daily date inside the 90-day window. |
| `wx_90d_valid_obs_count`, `wx_90d_expected_obs_count`, `wx_90d_coverage_pct` | int32 / float64 | Valid historical daily rows vs `90` expected days (`%`). |
| `wx_future_obs_excluded_count` | int32 | Count of input records rejected because `is_forecast=True`, `obs_date > today`, or `obs_date > reference_date`. |
| `wx_temporal_validation_status` | string | `valid_strict_cutoff_le_ref`, `rejected_future_observation_detected`, or explicit exclusion reason (`missing_sampling_date`, `imprecise_sampling_date_year_only_for_subannual_windows`). |

### 2.2 Revalidation Results on the 300-Row Pilot (`v0.2.0`)

During the 4-worker Open-Meteo archive revalidation pass (`281.07 s`), `204` of the `207` eligible rows succeeded on the first pass and `3` distinct SHC grid cells (`18_280_shc_2023-24.10134` in Assam, `20_322_shc_2023-24.2036` in Jharkhand, and `22_374_shc_2023-24.6993` in Chhattisgarh) encountered transient Open-Meteo API rate-limiting (`revalidation_archive_fetch_empty`). A polite sequential retry recovered all **3/3**, yielding **207/207 verified eligible weather rows** in `agrifusion_phase5_pilot_v0.2.0.parquet`:

- **Total rows verified:** `300` (`200` SHC, `100` WoSIS)
- **`valid_strict_cutoff_le_ref`:** `207` (`186` cycle-consistent SHC exact dates + `21` exact-day WoSIS dates; `100.0%` 30-day and 90-day daily coverage min/median across all `207` verified rows)
- **`missing_sampling_date`:** `14` (SHC audit rows rejected cleanly)
- **`imprecise_sampling_date_year_only_for_subannual_windows`:** `79` (WoSIS year-only rows rejected cleanly)
- **Future satellite acquisitions (`acq_date > sampling_date`):** **`0`** across Sentinel-1, Sentinel-2, and Landsat
- **Future weather observations (`wx_latest_obs_date > sampling_date`):** **`0`** directly verified from the saved Parquet columns

## 3. National SHC & WoSIS Temporal Alignment Audit

### 3.1 India Soil Health Card (5,181,660 Stored Rows)

Direct PostGIS audit grouped by `cycle`:

| Cycle | Total Rows | `ml_base_eligible` | Missing Date | Future Date | Off-Cycle Past Date | Cycle-Consistent Exact Date | Temporal Alignment Disposition |
|---|---:|---:|---:|---:|---:|---:|---|
| `2015-17` | 180,144 | 0 | 180,144 | 0 | 0 | 0 | **Excluded from time-dependent satellite matching** (`100%` missing dates across multi-year cycle); eligible only for static terrain/climatology screening after assay QC. |
| `2017-19` | 301,280 | 0 | 301,280 | 0 | 0 | 0 | **Excluded from time-dependent satellite matching** (`100%` missing dates). |
| `2019-21` | 216,223 | 0 | 216,223 | 0 | 0 | 0 | **Excluded from time-dependent satellite matching** (`100%` missing dates). |
| `2023-24` | 3,750,809 | 3,728,984 | 2,126 | 1 (`2027-03-17`) | 78 (`2020–2022`) | 3,748,604 | Cycle-consistent exact-date subset supports time-dependent extraction; `2,205` anomalous/missing rows excluded (`6_73_shc_2023-24.877` Rohtak `67.577E` also outside strict India longitude `>=68E`). |
| `2024-25` | 733,204 | 723,407 | 11 | 0 | 0 | 733,193 | Clean cycle-consistent exact dates across `2024`. |

Combining broad India bounds (`lat 6..38, lon 68..98`), `ml_base_eligible=True`, and cycle-consistent exact dates leaves **`4,450,177` time-dependent eligible SHC rows** spanning **`2,579,622` unique 6-decimal coordinate pairs**. Multi-year missing-date cycles (`2015-21`) must **never** receive synthetic midpoint dates (`e.g. YYYY-07-01`) for subannual NDVI/SAR matching; crop cover and soil moisture shift dramatically across Kharif/Rabi/Zaid seasons.

### 3.2 ISRIC WoSIS India (1,192 Horizons / 221 Profiles)

- `646` exact-day dates, `534` year-only dates, `12` missing/other.
- Only `31` horizons have `sampling_year >= 2013` and `0` have `sampling_year >= 2015`.
- Combining `ml_spatial_eligible=True` (`circa 100 m`, `216` horizons across `43` profiles) with `exact_day` AND modern satellite era (`>= 2013`) yields **`0` usable horizons**.
- Therefore WoSIS India is strictly separated from time-dependent modern satellite training and restricted to legacy/static terrain/climatology exploration or independent lab benchmark reference.

## 4. Regression Coverage

Added `test_weather_window_retains_full_temporal_provenance_and_blocks_future` and `test_flatten_and_summarize_detect_future_weather_violation` in [`test_phase5_step1_blockers.py`](file:///c:/OpenFarm/OpenFarm/services/api/tests/test_phase5_step1_blockers.py), verified inside the full `42/42` backend `unittest` run.
