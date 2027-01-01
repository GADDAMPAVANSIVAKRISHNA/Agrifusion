# Sentinel-1 Feature Adapter Report (`24` Predictors)

- **Authoritative Asset:** `COPERNICUS/S1_GRD_FLOAT` (10 m GRD IW, 20 m point buffer, 45-day lookback, single dominant orbit/pass).
- **Conventions Preserved:** `sigma0` linear power → `10 * log10(sigma0)` dB (single log transform; zero gamma0 substitution; zero Lee speckle filter; dual-pol `RVI = 4*VH/(VV+VH)` clipped `[0, 2]`).
- **Cached Parity (L2, `n=160`):** `24/24` `CACHED_NUMERICAL_PARITY` (formula/sequence-summary recomputation over cached post-reduced `gee_sat_dem` dicts — explicitly not raw pixel extraction).
- **Fresh GEE Parity (L3, `n=20` across `18` states):** **`24/24` `FRESH_EXTRACTION_PARITY`** (`max_abs_diff = 0.0`, S1 sequence JSON exact match `20/20`).
- **Live App Gap Retained:** Production `services/api/app/core/sar_processing.py` uses Planetary Computer `sentinel-1-rtc` `gamma0` with 3×3 Lee filtering. Gate 3 remains **`PARTIAL`**.
