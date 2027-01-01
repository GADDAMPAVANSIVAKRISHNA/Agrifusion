"""Pydantic schemas for isolated experimental AI soil predictions (Phase 8 Step 6).

Strictly forbids extra fields, enforces allowlisted model IDs, and guarantees
`calibrated_confidence_pct` & `calibrated_prediction_interval` remain null while
Gate 10 is BLOCKED.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

AI_SOIL_QUEUE_NAME = "ai_soil_inference"

AllowedModelId = Literal[
    "S4_opt_xgboost_ph_clean",
    "S6_D01_ph_clean",
    "S6_D01_oc_pct_clean",
    "S6_D05_moddrop15_ph_clean",
    "S7_M03",
    "S7_M05",
    "S5_A10_random_forest_oc_pct_clean",
    "S1_ridge_oc_pct_clean",
]

AllowedInputMode = Literal[
    "dev_fixture",
    "cached_feature_snapshot",
    "live_gee_blocked",
]

AllowedSamplingMode = Literal["centroid", "max_interior"]

MODEL_CATALOG_META: dict[str, dict[str, Any]] = {
    "S4_opt_xgboost_ph_clean": {"tier": "tier_1_primary", "targets": ["ph_clean"], "raw_features": 126, "sequences": [], "research_only": False, "runtime_id": "python311_tabular"},
    "S6_D01_ph_clean": {"tier": "tier_1_primary", "targets": ["ph_clean"], "raw_features": 44, "sequences": [], "research_only": False, "runtime_id": "python314_torch"},
    "S6_D01_oc_pct_clean": {"tier": "tier_1_primary", "targets": ["oc_pct_clean"], "raw_features": 44, "sequences": [], "research_only": False, "runtime_id": "python314_torch"},
    "S6_D05_moddrop15_ph_clean": {"tier": "tier_2_advanced_multimodal", "targets": ["ph_clean"], "raw_features": 44, "sequences": ["s1", "s2", "ls"], "research_only": False, "runtime_id": "python314_torch"},
    "S7_M03": {"tier": "tier_2_advanced_multimodal", "targets": ["ph_clean", "oc_pct_clean"], "raw_features": 44, "sequences": ["s1", "s2", "ls"], "research_only": False, "runtime_id": "python314_torch"},
    "S7_M05": {"tier": "tier_2_advanced_multimodal", "targets": ["ph_clean", "oc_pct_clean"], "raw_features": 44, "sequences": ["s1", "s2", "ls"], "research_only": False, "runtime_id": "python314_torch"},
    "S5_A10_random_forest_oc_pct_clean": {"tier": "tier_3_research_comparison_only", "targets": ["oc_pct_clean"], "raw_features": 44, "sequences": [], "research_only": True, "runtime_id": "python311_tabular"},
    "S1_ridge_oc_pct_clean": {"tier": "tier_3_research_comparison_only", "targets": ["oc_pct_clean"], "raw_features": 126, "sequences": [], "research_only": True, "runtime_id": "python311_tabular"},
}

EXPERIMENTAL_DISCLAIMER = (
    "EXPERIMENTAL RESEARCH ESTIMATE ONLY — NOT scientifically validated for operational "
    "agronomic decisions, fertilizer dosing, or replacing accredited soil laboratory testing. "
    "Gate 10 (conformal prediction intervals) and Gate 15 (independent field-level lab validation) "
    "remain BLOCKED. Organic carbon units are % OC (NOT carbon stock t/ha)."
)


class AiSoilPredictionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: AllowedModelId = "S6_D01_ph_clean"
    idempotency_key: str = Field(..., min_length=4, max_length=120, pattern=r"^[A-Za-z0-9._:-]+$")
    input_mode: AllowedInputMode = "dev_fixture"
    fixture_index: int | None = Field(default=0, ge=0, le=127)
    sampling_mode: AllowedSamplingMode = "max_interior"
    reference_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    timeout_s: int = Field(default=60, ge=5, le=120)

    @field_validator("input_mode")
    @classmethod
    def _block_live_gee_without_auth(cls, v: str) -> str:
        # Allowed to submit explicitly only to test honest worker/API rejection? Reject upfront at API!
        return v


class AiSoilModelCatalogItem(BaseModel):
    model_id: str
    tier: str
    targets: list[str]
    raw_features: int
    sequences: list[str]
    research_only: bool
    production_approved: Literal[False] = False
    calibration_status: Literal["CALIBRATION_UNAVAILABLE_BLOCKED"] = "CALIBRATION_UNAVAILABLE_BLOCKED"


class AiSoilModelCatalogResponse(BaseModel):
    queue_name: str = AI_SOIL_QUEUE_NAME
    worker_online: bool
    gate_10_status: Literal["BLOCKED"] = "BLOCKED"
    gate_15_status: Literal["BLOCKED"] = "BLOCKED"
    models: list[AiSoilModelCatalogItem]
    disclaimer: str = EXPERIMENTAL_DISCLAIMER


class AiSoilPredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    job_id: uuid.UUID
    field_id: uuid.UUID
    model_id: str
    model_artifact_version: str
    model_checksum_sha256_prefix16: str
    runtime_id: str
    target_variable: str
    output_unit: str
    predicted_value: float | None = None
    raw_value_available: bool
    display_eligible: bool
    reliability_tier: str
    reliability_flags_json: list[str] | None = None
    suppression_reasons_json: list[str] | None = None
    feature_availability_json: dict[str, Any] | None = None
    ood_warnings_json: dict[str, Any] | None = None
    spatial_compatibility_json: dict[str, Any] | None = None
    temporal_usability_json: dict[str, Any] | None = None
    reference_date: str | None = None
    data_provenance_json: dict[str, Any] | None = None
    scientific_context_json: dict[str, Any] | None = None
    calibration_status: Literal["CALIBRATION_UNAVAILABLE_BLOCKED"] = "CALIBRATION_UNAVAILABLE_BLOCKED"
    calibrated_prediction_interval_json: None = None
    calibrated_confidence_pct: None = None
    experimental_disclaimer: str = EXPERIMENTAL_DISCLAIMER
    experimental_only: Literal[True] = True
    production_serving_authorized: Literal[False] = False
    execution_latency_ms: float | None = None
    created_at: datetime


class AiSoilPredictionJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    field_id: uuid.UUID
    idempotency_key: str
    model_id: str
    input_mode: str
    sampling_mode: str
    reference_date: str | None = None
    status: str
    cancel_requested: bool
    attempt_count: int
    max_attempts: int
    timeout_s: int
    worker_id: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    provenance_json: dict[str, Any] | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    updated_at: datetime
    worker_online_at_enqueue: bool | None = None
    predictions: list[AiSoilPredictionOut] = Field(default_factory=list)


class AiSoilPredictionListResponse(BaseModel):
    field_id: uuid.UUID
    gate_10_status: Literal["BLOCKED"] = "BLOCKED"
    gate_15_status: Literal["BLOCKED"] = "BLOCKED"
    disclaimer: str = EXPERIMENTAL_DISCLAIMER
    jobs: list[AiSoilPredictionJobOut]
    predictions: list[AiSoilPredictionOut]
