"""Pydantic schemas for Landsat 8/9 Collection 2 L2 monitoring endpoints."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field


class LandsatJobRequest(BaseModel):
    date_from: date | None = None
    date_to: date | None = None
    max_cloud_cover: float = Field(80.0, ge=0.0, le=100.0)


class LandsatJobResponse(BaseModel):
    field_id: str
    job_id: str
    status: str
    message: str


class LandsatSceneDiscoveryItem(BaseModel):
    scene_id: str
    date: date
    datetime: str | None = None
    platform: str
    wrs_path: int | None = None
    wrs_row: int | None = None
    collection_tier: str | None = None
    cloud_cover_pct: float
    sun_elevation_deg: float | None = None


class LandsatObservationOut(BaseModel):
    id: uuid.UUID
    field_id: uuid.UUID
    scene_id: str
    acquisition_date: date
    acquisition_datetime: datetime | None = None
    platform: str
    wrs_path: int | None = None
    wrs_row: int | None = None
    collection_tier: str | None = None
    cloud_cover_scene_pct: float | None = None
    sun_elevation_deg: float | None = None
    optical_resolution_m: float
    thermal_native_resolution_m: float
    thermal_distributed_resolution_m: float
    independent_thermal_pixels_est: float | None = None
    small_field_thermal_warning: bool
    valid_pixel_pct: float | None = None
    clear_pixel_count: int | None = None
    total_pixel_count: int | None = None
    cloud_masked_pixel_count: int | None = None
    radsat_masked_pixel_count: int | None = None
    st_qa_kelvin_mean: float | None = None
    emissivity_mean: float | None = None
    blue_mean: float | None = None
    green_mean: float | None = None
    red_mean: float | None = None
    nir_mean: float | None = None
    swir1_mean: float | None = None
    swir2_mean: float | None = None
    ndvi_mean: float | None = None
    ndvi_median: float | None = None
    ndvi_stddev: float | None = None
    evi_mean: float | None = None
    evi_median: float | None = None
    savi_mean: float | None = None
    savi_median: float | None = None
    ndwi_mean: float | None = None
    ndwi_median: float | None = None
    ndmi_mean: float | None = None
    ndmi_median: float | None = None
    bsi_mean: float | None = None
    bsi_median: float | None = None
    bsi_stddev: float | None = None
    lst_c_mean: float | None = None
    lst_c_median: float | None = None
    lst_c_min: float | None = None
    lst_c_max: float | None = None
    lst_c_stddev: float | None = None
    lst_k_mean: float | None = None
    delta_ndvi: float | None = None
    delta_ndmi: float | None = None
    delta_lst_c: float | None = None
    thermal_stress_proxy: str | None = None
    rgb_tile_url: str | None = None
    ndvi_tile_url: str | None = None
    ndmi_tile_url: str | None = None
    lst_tile_url: str | None = None
    provider: str
    preprocessing_summary: str
    provenance_json: dict[str, Any] | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class LandsatTimeSeriesResponse(BaseModel):
    field_id: str
    field_area_ha: float | None = None
    count: int
    platforms_present: list[dict[str, Any]]
    small_field_thermal_warning: bool
    scientific_disclaimer: str
    provider_specs: dict[str, Any]
    items: list[LandsatObservationOut]
