"""Pydantic schemas for ISRIC WoSIS India measured reference soil data."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class WosisPropertySummaryItem(BaseModel):
    property_code: str
    label: str
    property_group: str
    unit: str
    observation_count: int
    profile_count: int
    min_value: float | None = None
    max_value: float | None = None
    mean_value: float | None = None


class WosisDatasetSummaryOut(BaseModel):
    total_sites: int
    total_profiles: int
    total_observations: int
    total_ml_horizons: int
    ml_spatial_eligible_horizons: int
    uncertain_location_profiles: int
    spatial_bounds: dict[str, float | None]
    temporal_coverage: dict[str, int | None]
    datasets: dict[str, int]
    positional_uncertainty: dict[str, int]
    missing_properties_note: str
    properties: list[WosisPropertySummaryItem]


class WosisObservationOut(BaseModel):
    wosis_layer_id: int
    layer_name: str | None = None
    upper_depth_cm: float
    lower_depth_cm: float
    organic_surface: bool
    property_code: str
    property_group: str
    value_avg: float
    raw_values_json: list[float] | None = None
    replicate_count: int
    unit: str
    method_summary: str
    dataset_id: str
    observation_date_str: str | None = None
    licence: str | None = None

    model_config = {"from_attributes": True}


class WosisProfileSummaryOut(BaseModel):
    wosis_profile_id: int
    profile_code: str | None = None
    wosis_site_id: int
    dataset_code: str
    sampling_year: int | None = None
    sampling_date_str: str | None = None
    latitude: float
    longitude: float
    positional_uncertainty_label: str
    is_location_uncertain: bool
    wrb_reference_soil_group: str | None = None
    fao_soil_unit: str | None = None
    usda_order_name: str | None = None
    primary_licence: str | None = None

    model_config = {"from_attributes": True}


class WosisProfileDetailOut(WosisProfileSummaryOut):
    metadata_json: dict[str, Any] | None = None
    observations: list[WosisObservationOut] = []


class WosisMlHorizonOut(BaseModel):
    wosis_layer_id: int
    wosis_profile_id: int
    wosis_site_id: int
    profile_code: str | None = None
    dataset_code: str
    layer_name: str | None = None
    upper_depth_cm: float
    lower_depth_cm: float
    midpoint_depth_cm: float
    thickness_cm: float
    organic_surface: bool
    latitude: float
    longitude: float
    positional_uncertainty_label: str
    is_location_uncertain: bool
    ml_spatial_eligible: bool
    sampling_year: int | None = None
    sampling_date_str: str | None = None
    wrb_reference_soil_group: str | None = None
    usda_order_name: str | None = None
    primary_licence: str | None = None
    ph_h2o: float | None = None
    ph_h2o_method: str | None = None
    ph_cacl2: float | None = None
    ph_cacl2_method: str | None = None
    ph_kcl: float | None = None
    ph_kcl_method: str | None = None
    soc_g_kg: float | None = None
    soc_method: str | None = None
    nitrogen_g_kg: float | None = None
    nitrogen_method: str | None = None
    phosphorus_retention_pct: float | None = None
    caco3_g_kg: float | None = None
    caco3_method: str | None = None
    cec_cmol_kg: float | None = None
    cec_method: str | None = None
    ecec_cmol_kg: float | None = None
    ec_1_2_ds_m: float | None = None
    ec_1_2_5_ds_m: float | None = None
    ec_sat_paste_ds_m: float | None = None
    clay_pct: float | None = None
    silt_pct: float | None = None
    sand_pct: float | None = None
    texture_method: str | None = None
    texture_class_usda: str | None = None
    texture_sum_pct: float | None = None
    texture_closure_ok: bool | None = None
    bd_fine_oven_dry_kg_dm3: float | None = None
    bd_fine_method: str | None = None
    bd_fine_33kpa_kg_dm3: float | None = None
    bd_whole_oven_dry_kg_dm3: float | None = None
    wc_33kpa_vol_pct: float | None = None
    wc_1500kpa_vol_pct: float | None = None
    water_ret_vol_method: str | None = None
    awc_measured_vol_pct: float | None = None
    wc_33kpa_grav_pct: float | None = None
    wc_1500kpa_grav_pct: float | None = None
    has_ph: bool
    has_soc: bool
    has_nitrogen: bool
    has_texture: bool
    has_water_retention: bool
    measured_property_count: int
    available_properties_json: list[str] | None = None

    model_config = {"from_attributes": True}


class WosisMlHorizonsPageOut(BaseModel):
    total: int
    limit: int
    offset: int
    spatial_eligible_only: bool
    items: list[WosisMlHorizonOut]


class WosisNearbyProfileItem(BaseModel):
    wosis_profile_id: int
    profile_code: str | None = None
    dataset_code: str
    latitude: float
    longitude: float
    distance_km: float
    positional_uncertainty_label: str
    is_location_uncertain: bool
    sampling_date_str: str | None = None
    wrb_reference_soil_group: str | None = None
    usda_order_name: str | None = None
    primary_licence: str | None = None
    horizon_count: int
    topsoil_preview: dict[str, Any] | None = None
    is_regional_reference: bool = True
    reference_note: str


class WosisNearbyResponse(BaseModel):
    field_id: str
    field_centroid: dict[str, float]
    radius_km: float
    spatial_eligible_only: bool
    count: int
    separation_notice: str
    nearby_profiles: list[WosisNearbyProfileItem]
