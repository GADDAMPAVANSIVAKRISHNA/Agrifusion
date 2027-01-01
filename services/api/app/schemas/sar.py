"""Pydantic schemas for Sentinel-1 SAR radar monitoring endpoints."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field


class SarJobRequest(BaseModel):
    date_from: date | None = None
    date_to: date | None = None
    orbit_state: str | None = Field(
        None, pattern="^(ascending|descending)$", description="Optional orbit filter"
    )


class SarJobResponse(BaseModel):
    field_id: str
    job_id: str
    status: str
    message: str


class SarSceneDiscoveryItem(BaseModel):
    scene_id: str
    date: date
    datetime: str | None = None
    platform: str | None = None
    instrument_mode: str = "IW"
    orbit_state: str
    relative_orbit: int | None = None
    absolute_orbit: int | None = None
    resolution_m: float = 10.0
    polarizations: list[str] = ["VV", "VH"]


class SarObservationOut(BaseModel):
    id: uuid.UUID
    field_id: uuid.UUID
    scene_id: str
    acquisition_date: date
    acquisition_datetime: datetime | None = None
    platform: str | None = None
    instrument_mode: str
    orbit_state: str
    relative_orbit: int | None = None
    absolute_orbit: int | None = None
    incidence_angle_deg: float | None = None
    spatial_resolution_m: float
    polarizations: str
    vv_linear_mean: float | None = None
    vh_linear_mean: float | None = None
    vv_db_mean: float | None = None
    vv_db_median: float | None = None
    vv_db_stddev: float | None = None
    vh_db_mean: float | None = None
    vh_db_median: float | None = None
    vh_db_stddev: float | None = None
    vv_vh_ratio_linear: float | None = None
    vh_vv_ratio_linear: float | None = None
    vv_vh_diff_db: float | None = None
    rvi_mean: float | None = None
    rvi_median: float | None = None
    rvi_p10: float | None = None
    rvi_p90: float | None = None
    rvi_stddev: float | None = None
    delta_vv_db: float | None = None
    delta_vh_db: float | None = None
    delta_rvi: float | None = None
    valid_pixel_pct: float | None = None
    radar_vegetation_proxy: str | None = None
    radar_moisture_proxy: str | None = None
    vv_tile_url: str | None = None
    vh_tile_url: str | None = None
    rvi_tile_url: str | None = None
    provider: str
    preprocessing_summary: str
    speckle_filter: str

    model_config = {"from_attributes": True}


class SarTimeSeriesResponse(BaseModel):
    field_id: str
    count: int
    orbits_present: list[dict[str, Any]]
    provider_info: dict[str, Any]
    scientific_disclaimer: str
    items: list[SarObservationOut]
