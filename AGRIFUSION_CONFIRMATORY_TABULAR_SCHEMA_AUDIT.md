# AgriFusion Confirmatory 126-Feature Tabular Schema Audit

- **Dataset:** `AGRIFUSION_CONFIRMATORY_TABULAR_126.parquet` (`948 × 151`)
- **Approved Predictor Counts:** `126` (`sentinel1=24`, `sentinel2=33`, `landsat=25`, `weather=34`, `terrain=10`)
- **Excluded Metadata Columns:** `25` columns explicitly isolated from model matrices: `sample_uid, slusi_id, location_group_id, spatial_block_25km_id, spatial_block_50km_id, spatial_block_100km_id, state_code, state_name, district_code, district_name, agroclimatic_region, sample_date, sampling_date_precision, source_dataset, source_cycle, latitude, longitude, sampling_season, completeness_tier, ls_lst_c_quality_flag, mod_sentinel1_sar, mod_sentinel2_optical, mod_landsat_c2_l2, mod_weather_windows, mod_terrain_dem`.
- **Target / Hash Columns:** `0` | **Duplicate UIDs:** `0` | **Infinite Numerics:** `0` | **Unseen `ter_landform_class` Categories:** `[]`.
- **Physical Bounds Check:** `1` predictor slightly above heuristic uncertainty threshold: `ls_st_qa_k_mean` reached `31.553 K` (>`30 K` heuristic flag) at Nicobars `shc_slusi_gps:35_603_shc_2023-24.174`; reflectance, $\sigma^0$ dB, linear ratios (`[1.08, 65.62]`), indices, weather, and DEM values all lie within valid physical instrument envelopes (see ocean caveat for the `2` Bay of Bengal sites).
- **Column-by-Column Matrix:** [AGRIFUSION_CONFIRMATORY_INPUT_COMPATIBILITY_MATRIX.csv](file:///C:/OpenFarm/OpenFarm/AGRIFUSION_CONFIRMATORY_INPUT_COMPATIBILITY_MATRIX.csv) (`151` rows).
