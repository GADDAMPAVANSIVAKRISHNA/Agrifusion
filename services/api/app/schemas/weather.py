"""Pydantic schemas - weather data."""

from __future__ import annotations

import uuid
from datetime import date, datetime

from pydantic import BaseModel


# ── Weather Daily Record ─────────────────────────────────────────────


class WeatherDailyOut(BaseModel):
    date: date
    temperature_2m_min: float | None = None
    temperature_2m_max: float | None = None
    temperature_2m_mean: float | None = None
    precipitation_sum: float | None = None
    et0_fao_mm: float | None = None
    soil_temperature_0cm: float | None = None
    soil_temperature_6cm: float | None = None
    soil_temperature_18cm: float | None = None
    soil_temperature_54cm: float | None = None
    soil_moisture_0_1cm: float | None = None
    soil_moisture_1_3cm: float | None = None
    soil_moisture_3_9cm: float | None = None
    soil_moisture_9_27cm: float | None = None
    soil_moisture_27_81cm: float | None = None
    vapor_pressure_deficit: float | None = None
    shortwave_radiation_sum: float | None = None
    wind_speed_10m_max: float | None = None
    cloud_cover_mean: int | None = None
    relative_humidity_mean: float | None = None
    source_dataset: str | None = None
    gdd_daily: float | None = None
    gdd_cumulative: float | None = None
    water_balance_30d_mm: float | None = None
    drought_index: float | None = None
    heat_stress_flag: bool | None = None

    model_config = {"from_attributes": True}


class WeatherForecastDay(BaseModel):
    date: date
    temperature_2m_min: float | None = None
    temperature_2m_max: float | None = None
    temperature_2m_mean: float | None = None
    precipitation_sum: float | None = None
    et0_fao_mm: float | None = None
    wind_speed_10m_max: float | None = None
    cloud_cover_mean: int | None = None


# ── Weather Summary ──────────────────────────────────────────────────


class WeatherSummaryOut(BaseModel):
    field_id: uuid.UUID
    period_start: date
    period_end: date
    avg_temperature: float | None = None
    min_temperature: float | None = None
    max_temperature: float | None = None
    total_precipitation: float | None = None
    total_et0: float | None = None
    water_deficit_mm: float | None = None
    gdd_cumulative: float | None = None
    frost_days: int = 0
    heat_stress_days: int = 0
    avg_soil_moisture_top: float | None = None
    drought_index: float | None = None
    drought_index_method: str = "moisture_balance_ratio_30d"
    gdd_base_temp_c: float = 10.0
    data_source: str = "open-meteo"
    last_updated: datetime | None = None


# ── Response Envelopes ───────────────────────────────────────────────


class WeatherLocation(BaseModel):
    latitude: float
    longitude: float


class WeatherResponse(BaseModel):
    field_id: uuid.UUID
    location: WeatherLocation
    data: list[WeatherDailyOut]
    forecast: list[WeatherForecastDay] = []
    summary: WeatherSummaryOut


class WeatherBackfillRequest(BaseModel):
    days: int = 90


class WeatherBackfillResponse(BaseModel):
    field_id: uuid.UUID
    status: str
    message: str


# ── Multi-Window Historical Weather & Terrain ────────────────────────


class WeatherWindowsResponse(BaseModel):
    field_id: str
    reference_date: date
    source: str
    source_type: str
    spatial_resolution_km: float
    regional_disclaimer: str
    windows: dict[str, dict]
    source_specs: dict[str, dict]


class FieldTerrainOut(BaseModel):
    field_id: str
    dem_source: str
    crs_epsg: int
    resolution_m: float
    local_context_km: float
    elevation_m: float | None = None
    elevation_median_m: float | None = None
    elevation_min_m: float | None = None
    elevation_max_m: float | None = None
    elevation_stddev_m: float | None = None
    relief_m: float | None = None
    slope_deg: float | None = None
    slope_pct: float | None = None
    aspect_deg: float | None = None
    northness: float | None = None
    eastness: float | None = None
    tri_m: float | None = None
    tpi_150m: float | None = None
    tpi_300m: float | None = None
    profile_curvature: float | None = None
    plan_curvature: float | None = None
    mean_curvature: float | None = None
    twi_mean: float | None = None
    landform_class: str | None = None
    drainage_proxy_label: str | None = None
    warnings: list[str] = []
    source_specs: dict[str, dict] = {}
    computed_at: datetime | None = None
