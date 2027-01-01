# AgriFusion Confirmatory Landsat 8 & 9 Collection 2 Level-2 Audit

- **Collections:** `LANDSAT/LC08/C02/T1_L2` + `LANDSAT/LC09/C02/T1_L2` (`30 m` optical / `~100 m` native TIRS thermal `ST_B10` distributed on `30 m` grid over `30 m` buffer, `60d` lookback, `QA_PIXEL & 63 == 0` and `QA_RADSAT == 0` > `25%` clear).
- **Available Sites:** `946 / 948` (`99.79%`), Spacecraft mix: `{"LANDSAT_9": 549, "LANDSAT_8": 397}`.
- **Status Breakdown:** `{"available": 946, "cloud_or_qa_radsat_filtered_lt25pct_clear": 2}`.
- **Thermal Quality Rule (`ls_lst_c_usable` vs `wx_30d_temp_mean_c`):** `{"preserved": 932, "missing": 16}` (`raw ls_lst_c_mean` preserved in raw file; quarantined where `< 0 C` and `|LST - Tair_30d| > 25 C`).
- **Physical Ranges (valid):** `NDVI = [-1.0000, 0.9120]`, `LST_usable C = [-3.92, 63.00]`.
- **60d Clear Scene Counts:** mean `8.407` (median `8.0`, max `21`, `7961` sequence steps).
- **Scale Caveat:** Thermal measurements (`ST_B10`) reflect ~100 m native TIRS resolution resampled to 30 m and never imply finer sub-field thermal support.
