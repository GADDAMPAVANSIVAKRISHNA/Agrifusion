# Landsat 8/9 Feature Adapter Report (`25` Predictors)

- **Authoritative Assets:** `LANDSAT/LC08/C02/T1_L2` + `LANDSAT/LC09/C02/T1_L2` (30 m optical, ~100 m native TIRS resampled to 30 m, 30 m buffer, 60-day lookback).
- **Scaling & QA:** `SR = DN * 0.0000275 - 0.2`; `ST_B10 = DN * 0.00341802 + 149.0 - 273.15` (°C); `ST_QA = DN * 0.01` (K); `QA_PIXEL & 63 == 0` and `QA_RADSAT == 0` and `clear_fraction > 25%`.
- **LST Quarantine Logic:** `ls_lst_c_usable` quarantines warm-season negative-LST cloud leaks (`lst < 0°C` AND `|lst - wx_30d_temp_mean_c| > 25°C`), retaining raw LST strictly in metadata. For temporal sequences (D05/M03/M05), self-contained physical floor `lst_c < -5.0°C` masks the LST channel while preserving valid NDVI.
- **Cached Parity (L2, `n=160`):** `25/25` `CACHED_NUMERICAL_PARITY`.
- **Fresh GEE Parity (L3, `n=20` across `18` states):** **`25/25` `FRESH_EXTRACTION_PARITY`** (`max_abs_diff = 0.0`, LS sequence JSON exact match `20/20`).
- **Pixel Resolution Caution:** Native TIRS thermal resolution is ~100 m (resampled to 30 m) — never treated as independent native 30 m thermal information.
