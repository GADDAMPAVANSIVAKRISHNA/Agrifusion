"""Target-specific feature allowlist, denylist, and leakage-guard enforcement."""

from __future__ import annotations

from typing import Any

# Base environmental & remote-sensing predictor groups allowed across point-soil targets
S1_PREDICTORS: tuple[str, ...] = (
    "s1_vv_db_mean",
    "s1_vh_db_mean",
    "s1_vv_vh_ratio_linear",
    "s1_vh_vv_ratio_linear",
    "s1_rvi_mean",
    "s1_days_before_ref",
)

S2_PREDICTORS: tuple[str, ...] = (
    "s2_ndvi_mean",
    "s2_days_before_ref",
)

LANDSAT_OPTICAL_PREDICTORS: tuple[str, ...] = (
    "ls_ndvi_mean",
    "ls_evi_mean",
    "ls_savi_mean",
    "ls_ndwi_mean",
    "ls_ndmi_mean",
    "ls_bsi_mean",
    "ls_valid_pixel_pct",
    "ls_days_before_ref",
)

LANDSAT_THERMAL_PREDICTORS: tuple[str, ...] = (
    "ls_lst_c_mean",
    "ls_st_qa_k_mean",
)

WEATHER_PREDICTORS: tuple[str, ...] = (
    "wx_7d_temp_mean_c",
    "wx_7d_precip_sum_mm",
    "wx_30d_temp_mean_c",
    "wx_30d_precip_sum_mm",
    "wx_30d_et0_sum_mm",
    "wx_30d_water_balance_mm",
    "wx_30d_vpd_mean_kpa",
    "wx_30d_soil_moisture_0_7cm",
    "wx_30d_soil_temp_0_7cm_c",
    "wx_90d_temp_mean_c",
    "wx_90d_precip_sum_mm",
    "wx_90d_et0_sum_mm",
    "wx_90d_water_balance_mm",
    "wx_90d_gdd_sum_c_days",
    "wx_90d_heat_days_gt35c",
)

TERRAIN_PREDICTORS: tuple[str, ...] = (
    "ter_elevation_m",
    "ter_slope_deg",
    "ter_aspect_deg",
    "ter_northness",
    "ter_eastness",
    "ter_tri_m",
    "ter_tpi_150m",
    "ter_twi_mean",
    "ter_profile_curvature",
    "ter_landform_class",
)

# Step 3 expanded predictor groups.  These are separate from source/reprovenance
# columns and retain sensor-specific units and native resolution.
STEP3_S1_PREDICTORS: tuple[str, ...] = S1_PREDICTORS + (
    "s1_scene_count_45d",
    "s1_vv_db_std_45d",
    "s1_vh_db_std_45d",
    "s1_rvi_mean_45d",
    "s1_delta_vv_db",
    "s1_delta_vh_db",
)

STEP3_S2_PREDICTORS: tuple[str, ...] = (
    "s2_b2_blue",
    "s2_b3_green",
    "s2_b4_red",
    "s2_b5_re1",
    "s2_b6_re2",
    "s2_b7_re3",
    "s2_b8_nir",
    "s2_b8a_nir_narrow",
    "s2_b11_swir1",
    "s2_b12_swir2",
    "s2_ndvi",
    "s2_evi",
    "s2_savi",
    "s2_ndwi",
    "s2_ndmi",
    "s2_bsi",
    "s2_ndre1",
    "s2_ndre2",
    "s2_ci_rededge",
    "s2_valid_pixel_pct",
    "s2_clear_scene_count_45d",
    "s2_ndvi_mean_45d",
    "s2_ndvi_std_45d",
    "s2_ndmi_mean_45d",
    "s2_bsi_mean_45d",
    "s2_days_before_ref",
)

STEP3_LANDSAT_PREDICTORS: tuple[str, ...] = (
    "ls_blue_mean",
    "ls_green_mean",
    "ls_red_mean",
    "ls_nir_mean",
    "ls_swir1_mean",
    "ls_swir2_mean",
    "ls_valid_pixel_pct",
    "ls_clear_scene_count_60d",
    "ls_ndvi_mean",
    "ls_evi_mean",
    "ls_savi_mean",
    "ls_ndwi_mean",
    "ls_ndmi_mean",
    "ls_bsi_mean",
    "ls_lst_c_usable",
    "ls_lst_c_mean",
    "ls_st_qa_k_mean",
    "ls_days_before_ref",
)

STEP3_WEATHER_PREDICTORS: tuple[str, ...] = WEATHER_PREDICTORS + (
    "wx_14d_temp_mean_c",
    "wx_14d_precip_sum_mm",
    "wx_14d_et0_sum_mm",
    "wx_60d_temp_mean_c",
    "wx_60d_precip_sum_mm",
    "wx_60d_et0_sum_mm",
    "wx_60d_water_balance_mm",
    "wx_30d_gdd_sum_c_days",
    "wx_30d_rh_mean_pct",
    "wx_30d_solar_rad_mean_mj_m2",
    "wx_30d_wind_max_mean_kmh",
    "wx_90d_soil_moisture_7_28cm",
    "wx_90d_soil_moisture_28_100cm",
    "wx_temp_7d_minus_30d_c",
    "wx_temp_30d_minus_90d_c",
    "wx_precip_7d_minus_30d_mm",
    "wx_precip_30d_minus_90d_mm",
    "wx_et0_30d_minus_90d_mm",
    "wx_water_balance_30d_minus_90d_mm",
)

STEP3_DERIVED_PREDICTORS: tuple[str, ...] = (
    "s1_vv_temporal_mean_db",
    "s1_vv_temporal_median_db",
    "s1_vv_temporal_min_db",
    "s1_vv_temporal_max_db",
    "s1_vv_temporal_std_db",
    "s1_vv_observation_count",
    "s1_vh_temporal_mean_db",
    "s1_vh_temporal_median_db",
    "s1_vh_temporal_min_db",
    "s1_vh_temporal_max_db",
    "s1_vh_temporal_std_db",
    "s1_vh_observation_count",
    "s1_rvi_temporal_mean",
    "s1_rvi_temporal_std",
    "s1_rvi_observation_count",
    "s2_ndvi_temporal_mean",
    "s2_ndvi_temporal_median",
    "s2_ndvi_temporal_min",
    "s2_ndvi_temporal_max",
    "s2_ndvi_temporal_std",
    "s2_ndvi_observation_count",
    "s2_ndmi_temporal_mean",
    "s2_bsi_temporal_mean",
    "ls_lst_temporal_mean_c",
    "ls_lst_temporal_median_c",
    "ls_lst_temporal_min_c",
    "ls_lst_temporal_max_c",
    "ls_lst_temporal_std_c",
    "ls_lst_observation_count",
    "ls_ndvi_temporal_mean",
    "ls_ndvi_temporal_std",
)

ALL_SHC_TARGET_COLS: tuple[str, ...] = (
    "soil_shc_ph",
    "soil_shc_oc_pct",
    "soil_shc_avail_n_kg_ha",
    "soil_shc_avail_p_kg_ha",
    "soil_shc_avail_k_kg_ha",
    "soil_shc_ec_ds_m",
    "soil_shc_s_ppm",
    "soil_shc_zn_ppm",
    "soil_shc_fe_ppm",
    "soil_shc_cu_ppm",
    "soil_shc_mn_ppm",
    "soil_shc_b_ppm",
)

ALL_WOSIS_TARGET_COLS: tuple[str, ...] = (
    "soil_wosis_ph_h2o",
    "soil_wosis_ph_h2o_method",
    "soil_wosis_ph_cacl2",
    "soil_wosis_ph_kcl",
    "soil_wosis_soc_g_kg",
    "soil_wosis_soc_method",
    "soil_wosis_total_n_g_kg",
    "soil_wosis_nitrogen_method",
    "soil_wosis_clay_pct",
    "soil_wosis_silt_pct",
    "soil_wosis_sand_pct",
    "soil_wosis_cec_cmol_kg",
    "soil_wosis_ec_sat_ds_m",
    "soil_wosis_ec_1_2_5_ds_m",
    "soil_wosis_bd_fine_kg_dm3",
    "soil_wosis_wc33_vol_pct",
    "soil_wosis_wc1500_vol_pct",
)

SPLIT_AND_ID_DENYLIST: tuple[str, ...] = (
    "sample_uid",
    "data_source",
    "source_record_id",
    "source_provenance",
    "state_name",
    "district_name",
    "cycle_or_dataset",
    "agroclimatic_region",
    "region_info",
    "latitude",
    "longitude",
    "coordinate_valid",
    "spatial_uncertainty",
    "spatial_block_10km_id",
    "spatial_block_50km_id",
    "profile_or_survey_group_id",
    "sampling_date",
    "sampling_date_precision",
    "depth_top_cm",
    "depth_bottom_cm",
    "depth_basis",
    "ml_eligible_flag",
    "completeness_tier",
    "suitability_warnings_json",
    "exclusion_reasons_json",
    "s1_status_or_reason",
    "s2_status_or_reason",
    "landsat_status_or_reason",
    "weather_status_or_reason",
    "mod_sentinel1_sar",
    "mod_sentinel2_optical",
    "mod_landsat_c2_l2",
    "mod_weather_windows",
    "mod_terrain_dem",
    "mod_soil_lab",
    "s1_scene_id",
    "s1_acquisition_date",
    "s1_orbit_state",
    "s1_relative_orbit",
    "s2_scene_id",
    "s2_acquisition_date",
    "ls_scene_id",
    "ls_platform",
    "ls_acquisition_date",
    "wx_reference_date",
    "wx_source",
    "wx_earliest_obs_date",
    "wx_latest_obs_date",
    "wx_30d_window_start_date",
    "wx_30d_window_end_date",
    "wx_30d_earliest_obs_date",
    "wx_30d_latest_obs_date",
    "wx_30d_valid_obs_count",
    "wx_30d_expected_obs_count",
    "wx_30d_coverage_pct",
    "wx_90d_window_start_date",
    "wx_90d_window_end_date",
    "wx_90d_earliest_obs_date",
    "wx_90d_latest_obs_date",
    "wx_90d_valid_obs_count",
    "wx_90d_expected_obs_count",
    "wx_90d_coverage_pct",
    "wx_future_obs_excluded_count",
    "wx_temporal_validation_status",
)

EXTERNAL_LEAKAGE_DENYLIST_NOTES: dict[str, str] = {
    "shc_village_aggregates": "Village-level nutrient class counts (High/Medium/Low, Sufficient/Deficient) share DAC survey lineage with SLUSI GPS points; strictly denied as predictor features.",
    "shc_district_summaries": "District-level summary aggregates derived from SHC samples leak local target distributions; strictly denied.",
    "soilgrids_250m_same_target": "SoilGrids v2.0 was trained on ISRIC WoSIS profiles; using SoilGrids predictions as inputs risks training-sample overlap leakage and is restricted to standalone reference comparison unless non-overlap is proven.",
    "co_measured_lab_assays": "Other soil properties measured on the same SHC card or WoSIS horizon (e.g., EC, OC, P, K, texture) are unavailable during remote field inference and cause co-assay leakage; strictly denied in remote-sensing soil models.",
    "target_derived_classes_and_masks": "Low/Medium/High classes, outlier counts/flags, pk_ml_advisory, and completeness/missingness flags that encode survey year/outlier status are denied.",
    "future_observations_and_forecasts": "Any satellite acquisition or historical weather day with date > valid sampling_date, plus any forecast_daily record (is_forecast=True), is strictly denied.",
}


def build_target_allowlist_spec(target_name: str, *, mode: str = "dynamic_multimodal") -> dict[str, Any]:
    """Return strict allowlist/denylist specification for a single prediction target.

    Modes:
    - 'dynamic_multimodal': Sentinel-1 + Sentinel-2 + Landsat + Weather + Terrain (requires cycle-consistent exact date).
    - 'static_environmental': Terrain + long-term historical climate regime only (no subannual satellite matching).
    - 'blocked_no_labels': Target lacks verified training labels (e.g., satellite crop disease).
    """
    if mode == "blocked_no_labels":
        allowed: list[str] = []
    elif mode == "static_environmental":
        allowed = list(TERRAIN_PREDICTORS)
    else:
        allowed = list(
            STEP3_S1_PREDICTORS
            + STEP3_S2_PREDICTORS
            + STEP3_LANDSAT_PREDICTORS
            + STEP3_WEATHER_PREDICTORS
            + TERRAIN_PREDICTORS
            + STEP3_DERIVED_PREDICTORS
        )

    denied = list(ALL_SHC_TARGET_COLS + ALL_WOSIS_TARGET_COLS + SPLIT_AND_ID_DENYLIST)
    return {
        "target_column": target_name,
        "mode": mode,
        "allowed_predictors": allowed,
        "denied_columns": denied,
        "external_leakage_prohibitions": EXTERNAL_LEAKAGE_DENYLIST_NOTES,
        "conditional_cautions": [
            "Keep Sentinel-2 and Landsat reflectance indices separate unless explicit HLS bandpass harmonization is validated.",
            "Keep Sentinel-1 features filtered/conditioned by orbit_state & relative_orbit provenance.",
            "Historical weather windows (~11.1 km ERA5-Land) are regional reanalysis proxies, not station readings.",
            "Landsat thermal LST uses ~100 m native TIRS support distributed on 30 m grid.",
            "WoSIS total N (g/kg) and SHC available N (kg/ha) must never be pooled as a single target.",
        ],
    }


def validate_predictor_matrix_columns(
    feature_columns: list[str] | set[str],
    target_column: str,
    *,
    mode: str = "dynamic_multimodal",
) -> list[str]:
    """Return list of leakage/policy violation messages (empty list means clean)."""
    spec = build_target_allowlist_spec(target_column, mode=mode)
    allowed_set = set(spec["allowed_predictors"])
    denied_set = set(spec["denied_columns"])
    cols = list(feature_columns)

    violations: list[str] = []
    for c in cols:
        if c == target_column:
            violations.append(f"Direct target column leakage: '{c}' present in predictors.")
        elif c in denied_set:
            violations.append(f"Denied column present in predictors: '{c}'.")
        elif c not in allowed_set:
            violations.append(f"Unapproved predictor column not on allowlist for {mode}: '{c}'.")
    return violations
