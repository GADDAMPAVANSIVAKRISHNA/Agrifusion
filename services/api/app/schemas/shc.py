"""Pydantic schemas for India Soil Health Card (SHC) endpoints."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel


class ShcOverviewOut(BaseModel):
    slusi_point_samples_total: int
    slusi_ml_base_eligible_total: int
    village_aggregate_records_total: int
    village_macro_tests_total: int
    states_covered: int
    districts_covered: int
    cycles: dict[str, dict[str, int]]
    nutrients_supported: dict[str, Any]
    ml_suitability: dict[str, Any]
    sources: list[dict[str, Any]] = []
    slusi_cleaning_audit: dict[str, Any] = {}
    village_csv_audit: dict[str, Any] = {}


class ShcStateOut(BaseModel):
    state_code: str
    state_name: str
    slusi_sample_count: int
    ml_eligible_count: int
    village_aggregate_rows: int
    district_count: int


class ShcDistrictOut(BaseModel):
    state_code: str
    state_name: str | None = None
    district_code: str
    district_name: str | None = None
    cycle: str
    slusi_sample_count: int
    ml_eligible_count: int
    village_count: int
    village_macro_tests: int
    medians: dict[str, Any] | None = None


class ShcVillageAggregateOut(BaseModel):
    year: str
    state_code: str
    state_name: str
    district_code: str
    district_name: str
    block_code: str
    block_name: str
    village_code: str
    village_name: str
    spatial_granularity: str
    has_gps: bool
    n_high: int | None = None
    n_medium: int | None = None
    n_low: int | None = None
    p_high: int | None = None
    p_medium: int | None = None
    p_low: int | None = None
    k_high: int | None = None
    k_medium: int | None = None
    k_low: int | None = None
    oc_high: int | None = None
    oc_medium: int | None = None
    oc_low: int | None = None
    ph_acidic: int | None = None
    ph_neutral: int | None = None
    ph_alkaline: int | None = None
    ec_non_saline: int | None = None
    ec_saline: int | None = None
    s_sufficient: int | None = None
    s_deficient: int | None = None
    zn_sufficient: int | None = None
    zn_deficient: int | None = None
    fe_sufficient: int | None = None
    fe_deficient: int | None = None
    cu_sufficient: int | None = None
    cu_deficient: int | None = None
    mn_sufficient: int | None = None
    mn_deficient: int | None = None
    b_sufficient: int | None = None
    b_deficient: int | None = None
    total_macro_samples: int | None = None
    source: str
    licence: str

    model_config = {"from_attributes": True}


class ShcVillagesPageOut(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[ShcVillageAggregateOut]


class ShcSampleOut(BaseModel):
    slusi_id: str
    computed_id: str | None = None
    cycle: str
    sample_date: date | None = None
    state_code: str
    state_name: str | None = None
    district_code: str
    district_name: str | None = None
    subdistrict_name: str | None = None
    village_name: str | None = None
    latitude: float
    longitude: float
    n_kg_ha: float | None = None
    p_kg_ha: float | None = None
    k_kg_ha: float | None = None
    oc_pct: float | None = None
    ph: float | None = None
    ec_ds_m: float | None = None
    s_ppm: float | None = None
    zn_ppm: float | None = None
    fe_ppm: float | None = None
    cu_ppm: float | None = None
    mn_ppm: float | None = None
    b_ppm: float | None = None
    outlier_count: int
    ml_base_eligible: bool
    pk_ml_advisory: str
    source: str
    licence: str

    model_config = {"from_attributes": True}


class ShcSamplesPageOut(BaseModel):
    limit: int
    offset: int
    returned: int
    ml_suitability: dict[str, Any]
    items: list[ShcSampleOut]


class ShcFieldContextOut(BaseModel):
    field_id: str
    field_centroid: dict[str, float]
    search_radius_km: float
    slusi_sample_count: int
    slusi_ml_eligible_count: int
    nearest_sample_km: float | None = None
    cycles: dict[str, int]
    districts_in_radius: list[dict[str, Any]]
    nutrient_medians: dict[str, Any]
    village_aggregates: list[dict[str, Any]]
    p_and_k_advisory: str
    sources: list[str]
    limitations: list[str]
    separation_notice: str
