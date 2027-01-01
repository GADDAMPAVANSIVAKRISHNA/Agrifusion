# AgriFusion Confirmatory Sentinel-2 Optical Audit

- **Collection:** `COPERNICUS/S2_SR_HARMONIZED` (`scale=0.0001`, NO extra PB04.00 `-0.1` double-offset, `20 m` point buffer at `20 m` canonical scale, `45d` lookback `obs_date <= sample_date`, `SCL not in {0,1,3,8,9,10}` > `25%` clear pixel threshold).
- **Available Sites:** `935 / 948` (`98.63%`).
- **Status / Exclusion Breakdown:** `{"available": 935, "cloud_or_scl_qa_filtered_lt25pct_clear": 13}` (strictly physical cloud/monsoon screening where `s2_raw_overpass_count_45d > 0`; zero cloudy pixels filled synthetically).
- **45d Clear Scene Counts:** mean `9.343` (median `7.0`, max `63` among available sites; `8736` total sequence steps).
- **Physical Index Ranges (valid):** `NDVI = [-0.3053, 0.9277]`, `EVI = [-1.0000, 0.8044]`, `NDMI = [-0.3827, 0.9122]`, `BSI = [-0.4937, 0.3838]`.
