# AgriFusion Confirmatory Temporal Eligibility & Window Audit

- **Unseen 50 km Block Legacy Exclusions (`80,670 -> 5,635`):** `75,035` coordinate-valid rows in unseen 50 km blocks failed Phase 5 `temporal_eligible == True` strictly because their sampling dates were `missing` across earlier SHC cycles (`2019-21`: `30,366`, `2017-19`: `28,346`, `2015-17`: `16,323`). **Zero** imprecise or year-only dates were fabricated into synthetic dates.
- **Confirmed Exact-Day Span (`Final n=948`):**
  - `sampling_date_precision == "exact_day"`: **`100%`** (`948 / 948`).
  - Date Range: **`2023-01-12` to `2024-07-24`** (all strictly consistent with survey cycles `2023-24`: `912`, `2024-25`: `36`; calendar years `2023`: `131`, `2024`: `817`).
  - Future Dates (`> CURRENT_DATE`): **`0`**.

## Pre-Sampling Modality Archive Compatibility (Lookback Bounded Strictly `<= sample_date`)

| Modality | Approved Lookback | Earliest Window Start Needed | Operational Archive Start | Eligibility Across `948` Final Sites |
| :--- | :---: | :---: | :---: | :--- |
| **Sentinel-1 `COPERNICUS/S1_GRD_FLOAT` (`sigma0`)** | `45d` (`<= sample_date`) | `2022-11-28` | `2014-10-01` (India IW `2016+`) | **100% Temporally Eligible** (post-launch by `> 6` yrs; `0` future scenes allowed). |
| **Sentinel-2 `COPERNICUS/S2_SR_HARMONIZED`** | `45d` (`<= sample_date`) | `2022-11-28` | `2015-07-01` (`PB04` harmonized) | **100% Temporally Eligible** (note Step 2 must enforce optical SCL masking cleanly). |
| **Landsat 8/9 `LC08/LC09 C02 T1_L2`** | `60d` (`<= sample_date`) | `2022-11-13` | `2013-04-01` (L8) / `2021-10-31` (L9) | **100% Temporally Eligible** (dual-satellite `L8+L9` cadence active across `2023–2024`). |
| **ERA5-Land `ECMWF/ERA5_LAND/DAILY_AGGR` / Open-Meteo** | `7, 14, 30, 60, 90d` | `2022-10-14` | `1940-01-01` / `1950+` | **100% Temporally Eligible** (verified live HTTP 200 on `2022-10-14..2023-01-12` and `2024-07-24` windows). |
| **Terrain (`COPERNICUS/DEM/GLO30_2024_1`, `MERIT/Hydro`)** | Static | N/A | Static DEM | **100% Compatible**. |
