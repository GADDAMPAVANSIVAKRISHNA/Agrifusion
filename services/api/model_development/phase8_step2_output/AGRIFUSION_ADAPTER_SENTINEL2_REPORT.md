# Sentinel-2 Feature Adapter Report (`33` Predictors)

- **Authoritative Asset:** `COPERNICUS/S2_SR_HARMONIZED` (scale `0.0001`, **zero extra offset**, `SCL not in {0,1,3,8,9,10}`, `clear_fraction > 25%`, 20 m point buffer, 45-day lookback).
- **Bands & Indices:** 10 SR bands (`B2–B8A, B11, B12`) + 9 indices (`NDVI, EVI, SAVI, NDWI, NDMI, BSI, NDRE1, NDRE2, CI_rededge`) + 45-day summary stats & sequence counts.
- **Sequence Truncation Verified:** Across `n=8,500` dev samples, raw max S2 sequence length is **`99`** (`62` rows exceed `cap=32`). `sequence_builder.py` keeps the **most recent 32** observations chronologically (oldest→newest).
- **Cached Parity (L2, `n=160`):** `33/33` `CACHED_NUMERICAL_PARITY` (raw-band index + sequence summary recomputation from cached dicts).
- **Fresh GEE Parity (L3, `n=20` across `18` states):** **`33/33` `FRESH_EXTRACTION_PARITY`** (S2 sequence JSON exact match `20/20`; single 6th-dp rounding diff: `s2_ndmi_temporal_mean` max_abs_diff=`1e-06`).
- **Live App Gap Retained:** Production OpenFarm persists only 5 COG indices (missing raw bands, red-edge, BSI, 45-day stats). Gate 3 remains **`PARTIAL`**.
