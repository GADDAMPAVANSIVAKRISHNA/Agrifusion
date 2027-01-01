# AgriFusion multimodal pilot data dictionary

## Row meaning and null handling

The pilot schema is one source-specific label row per SLUSI/SHC point or WoSIS horizon. Its features are summaries from the most recent eligible scene/window on or before the sampling date, plus static terrain. It does not merge an SHC target with a WoSIS target. A null means unavailable or unmeasured, not zero. Consult [AGRIFUSION_FEATURE_SCHEMA.json](./AGRIFUSION_FEATURE_SCHEMA.json) for the exact 116 flattened column names and the typed field groups.

The schema is not yet a full training-ready release: the point extractor currently writes S2 NDVI only, SHC depth is an assumed standard in the pilot (not a per-row measurement), and source-specific assay methods are missing for SHC.

## Provenance and grouping columns

| Columns | Type / units | Meaning |
|---|---|---|
| `sample_uid`, `data_source`, `source_record_id` | string | Stable row identity and originating source/id. `sample_uid` must be unique. |
| `source_provenance`, `cycle_or_dataset`, `region_info` | string | Source/license and source-specific lineage. |
| `state_name`, `district_name`, `agroclimatic_region` | string | Stratification descriptors; do not use administrative labels as a substitute for spatial blocking. |
| `latitude`, `longitude` | float64, decimal degrees | WGS84 point. |
| `coordinate_valid` | bool | Basic coordinate validity; does not establish true GPS accuracy. |
| `spatial_uncertainty` | string | Reported uncertainty category. SHC point accuracy is unverified; WoSIS uncertainty may be circa 100 m, 1–10 km, or >10 km. |
| `spatial_block_10km_id`, `spatial_block_50km_id` | string | Current approximate degree-grid grouping IDs. These are not equal-distance metric grids and should not be treated as final leakage-proof blocks. |
| `profile_or_survey_group_id` | string | Groups WoSIS horizons by profile and SHC samples by rounded coordinates; strengthen with explicit source IDs and distance-based clustering before model splitting. |
| `sampling_date`, `sampling_date_precision` | ISO date string / category | Exact day required for subannual temporal matching. SHC dates must also fall within the reported survey-cycle years; year-only, missing, invalid, cycle-mismatched/unknown, and future dates are ineligible for satellite/weather windows. A cycle mismatch retains the source-reported date for audit but is not a trusted temporal cutoff. |
| `depth_top_cm`, `depth_bottom_cm` | float64, cm | Measured WoSIS horizon depths or assumed SHC 0–15 cm pilot depth; `depth_basis` distinguishes them. |

## Modality masks, status, and quality

| Columns | Type | Meaning |
|---|---|---|
| `mod_sentinel1_sar`, `mod_sentinel2_optical`, `mod_landsat_c2_l2`, `mod_weather_windows`, `mod_terrain_dem`, `mod_soil_lab` | bool | Whether that modality yielded features/label data for this row. |
| `ml_eligible_flag` | bool | Source/date/spatial base eligibility only; not sufficient to certify a target as trainable. |
| `completeness_tier` | string | `complete_all_modalities`, partial, excluded/terrain-only, or extraction failure classification. |
| `suitability_warnings_json`, `exclusion_reasons_json` | JSON-encoded string arrays | Source, coordinate, temporal, outlier, missing-modality, and target warnings. |
| `s1_status_or_reason`, `s2_status_or_reason`, `landsat_status_or_reason`, `weather_status_or_reason` | string | Availability or explicit reason for an unavailable feature. |

## Satellite features

| Prefix / columns | Units | Provenance and interpretation |
|---|---|---|
| `s1_scene_id`, `s1_acquisition_date`, `s1_days_before_ref`, `s1_orbit_state`, `s1_relative_orbit` | id/date/days/category | Sentinel-1 source scene and temporal/orbit metadata. |
| `s1_vv_db_mean`, `s1_vh_db_mean` | dB | Mean backscatter. Backscatter is sensitive to geometry, roughness, moisture, and canopy; not a direct soil test. |
| `s1_vv_vh_ratio_linear`, `s1_vh_vv_ratio_linear` | linear ratio | Ratios computed in linear power, not by dividing dB values. |
| `s1_rvi_mean` | dimensionless | Dual-pol RVI from linear-power VV/VH. Proxy only. |
| `s2_scene_id`, `s2_acquisition_date`, `s2_days_before_ref`, `s2_ndvi_mean` | id/date/days/dimensionless | Point-pilot S2 fields currently include NDVI only. Field operational layers additionally include EVI, SAVI, NDWI, and NDMI; these are not present in the point pilot and must not be synthesized from a different field/pixel. |
| `ls_scene_id`, `ls_platform`, `ls_acquisition_date`, `ls_days_before_ref` | id/category/date/days | Landsat 8/9 scene metadata. |
| `ls_valid_pixel_pct` | percent | Percentage of pixels retained after QA masks. |
| `ls_ndvi_mean`, `ls_evi_mean`, `ls_savi_mean`, `ls_ndwi_mean`, `ls_ndmi_mean`, `ls_bsi_mean` | dimensionless | Landsat C2 L2 reflectance indices. Preserve sensor identity and do not pool unharmonized Sentinel-2 values. |
| `ls_lst_c_mean` | degrees Celsius | Surface temperature scaled from C2 L2 ST_B10; thermal native support is approximately 100 m despite 30 m distributed pixels. |
| `ls_st_qa_k_mean` | Kelvin | Mean ST_QA temperature-uncertainty value, not mean land-surface temperature. |

The operational pipelines apply Sentinel-2 optical scaling/masking, provider-specific Sentinel-1 preprocessing and nodata filtering, and Landsat C2 scaling plus QA_PIXEL/QA_RADSAT masking. Sentinel-1 dB-to-linear conversion precedes polarimetric ratios/RVI. See the integration report and tested processing modules for exact formulas.

## Weather and terrain

| Columns | Units | Meaning |
|---|---|---|
| `wx_7d_temp_mean_c`, `wx_30d_temp_mean_c`, `wx_90d_temp_mean_c` | degrees Celsius | Mean near-surface temperature in trailing windows. |
| `wx_7d_precip_sum_mm`, `wx_30d_precip_sum_mm`, `wx_90d_precip_sum_mm` | mm | Trailing precipitation totals. |
| `wx_30d_et0_sum_mm`, `wx_90d_et0_sum_mm` | mm | Reference evapotranspiration sums. |
| `wx_30d_water_balance_mm`, `wx_90d_water_balance_mm` | mm | Precipitation minus ET0; modeled regional context. |
| `wx_30d_vpd_mean_kpa` | kPa | Vapor-pressure deficit. |
| `wx_30d_soil_moisture_0_7cm` | volumetric fraction | Reanalysis soil-moisture proxy at shallow depth; not field-measured moisture. |
| `wx_30d_soil_temp_0_7cm_c` | degrees Celsius | Reanalysis near-surface soil temperature. |
| `wx_90d_gdd_sum_c_days` | Celsius-days | Accumulated degree-days using configured base temperature. |
| `wx_90d_heat_days_gt35c` | days | Count of days exceeding the configured heat threshold. |
| `ter_elevation_m`, `ter_tri_m`, `ter_tpi_150m` | m | Elevation, terrain ruggedness, and local position index. |
| `ter_slope_deg`, `ter_aspect_deg` | degrees | Slope and compass aspect. |
| `ter_northness`, `ter_eastness` | dimensionless | Circular aspect components. |
| `ter_twi_mean` | dimensionless | Local D8 terrain wetness proxy, not measured soil drainage. |
| `ter_profile_curvature` | 1/m | Profile curvature. |
| `ter_landform_class` | category | Derived terrain class. |

ERA5-Land/Open-Meteo values are model/reanalysis estimates around an approximately 11 km grid, not station readings. Weather windows must be capped at the sampling date; the stored forecast row is never historical training input. Copernicus DEM is static 30 m input; terrain metrics are spatially aggregated proxies.

## Soil target columns

### SHC / SLUSI

| Columns | Units | Interpretation |
|---|---|---|
| `soil_shc_ph` | pH scale | SHC pH; exact reagent/protocol not recorded per point in the current table. |
| `soil_shc_oc_pct` | percent | Reported organic carbon. Keep distinct from WoSIS SOC g/kg unless assay and conversion are justified. |
| `soil_shc_avail_n_kg_ha` | kg/ha | SHC available/extractable N. Not WoSIS total N g/kg. |
| `soil_shc_avail_p_kg_ha`, `soil_shc_avail_k_kg_ha` | kg/ha | SHC available P/K. Management sensitive; WoSIS P retention and absent WoSIS exchangeable K are not equivalents. |
| `soil_shc_ec_ds_m` | dS/m | SHC electrical conductivity; method is not recorded per point. |
| `soil_shc_s_ppm`, `soil_shc_zn_ppm`, `soil_shc_fe_ppm`, `soil_shc_cu_ppm`, `soil_shc_mn_ppm`, `soil_shc_b_ppm` | ppm | SHC micronutrient/sulfur measurements, with source-specific zero/outlier/method uncertainty. |

### WoSIS

| Columns | Units | Interpretation |
|---|---|---|
| `soil_wosis_ph_h2o`, `soil_wosis_ph_h2o_method` | pH / method string | pH in water; method and dilution ratio must be retained. |
| `soil_wosis_ph_cacl2`, `soil_wosis_ph_kcl` | pH | Different solutions; do not pool as one pH target without a validated harmonization protocol. |
| `soil_wosis_soc_g_kg`, `soil_wosis_soc_method` | g/kg / method | Soil organic carbon. Method heterogeneity remains. |
| `soil_wosis_total_n_g_kg`, `soil_wosis_nitrogen_method` | g/kg / method | Total N; not SHC available N. |
| `soil_wosis_clay_pct`, `soil_wosis_silt_pct`, `soil_wosis_sand_pct` | percent | Method-sensitive particle-size fractions; closure checks are required. |
| `soil_wosis_cec_cmol_kg` | cmol(c)/kg | Buffered pH 7 CEC in the flattened pilot; ECEC remains a distinct property. |
| `soil_wosis_ec_sat_ds_m`, `soil_wosis_ec_1_2_5_ds_m` | dS/m | Separate extraction ratios; do not pool. |
| `soil_wosis_bd_fine_kg_dm3` | kg/dm3 | Fine-earth oven-dry bulk density. |
| `soil_wosis_wc33_vol_pct`, `soil_wosis_wc1500_vol_pct` | volumetric percent | Water retention at 33 and 1500 kPa. |

WoSIS plant-available P is absent: the available phosphorus-retention field measures sorption capacity, not Olsen/Bray P. Exchangeable K and SHC micronutrient equivalents are not available in the imported WoSIS layers.

## Parquet and manifest requirements

Use a versioned dataset directory with Zstandard-compressed Parquet and a sidecar provenance manifest. Preserve original units, sources, assay methods, sampling depth, exact date precision, positional uncertainty, extraction windows, sensor/provider/scenes, target-specific null counts, software/code versions, source license notices, and file checksums. Do not partition on sample identifiers or coordinates. See the [feature schema](./AGRIFUSION_FEATURE_SCHEMA.json) and [leakage-safe splitting plan](./AGRIFUSION_DATA_SPLITTING_STRATEGY.md).
