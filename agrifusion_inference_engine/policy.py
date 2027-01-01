"""Strict RFC-8259 inference output contract & scientific prediction safety policy (Stage 4C)."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from . import ENGINE_VERSION, OUTPUT_CONTRACT_VERSION
from .registry import MODEL_PHYSICAL_LIMITS, TARGET_UNITS


class PolicyStatus(str, Enum):
    EXPERIMENTAL_PREDICTION_AVAILABLE = "EXPERIMENTAL_PREDICTION_AVAILABLE"
    EXTERNAL_VALIDATION_REQUIRED = "EXTERNAL_VALIDATION_REQUIRED"
    MODEL_ARTIFACT_INVALID = "MODEL_ARTIFACT_INVALID"
    INCOMPATIBLE_RUNTIME = "INCOMPATIBLE_RUNTIME"
    INVALID_FEATURE_SCHEMA = "INVALID_FEATURE_SCHEMA"
    MISSING_REQUIRED_MODALITY = "MISSING_REQUIRED_MODALITY"
    INSUFFICIENT_FEATURE_COVERAGE = "INSUFFICIENT_FEATURE_COVERAGE"
    OUT_OF_DISTRIBUTION = "OUT_OF_DISTRIBUTION"
    UNSUPPORTED_SPATIAL_SUPPORT = "UNSUPPORTED_SPATIAL_SUPPORT"
    OPERATIONAL_DATE_UNVERIFIED = "OPERATIONAL_DATE_UNVERIFIED"
    NUMERICALLY_INVALID_OUTPUT = "NUMERICALLY_INVALID_OUTPUT"
    PHYSICALLY_IMPLAUSIBLE_OUTPUT = "PHYSICALLY_IMPLAUSIBLE_OUTPUT"
    PRODUCTION_SERVING_BLOCKED = "PRODUCTION_SERVING_BLOCKED"
    RESEARCH_ONLY_MODEL = "RESEARCH_ONLY_MODEL"


def evaluate_output_safety(
    *,
    raw_value: Any,
    target: str,
    model_entry: dict[str, Any],
    ood_result: dict[str, Any] | None = None,
    spatial_statuses: list[str] | None = None,
    operational_date_status: str | None = None,
    missing_modalities: list[str] | None = None,
) -> dict[str, Any]:
    """Separate raw numerical execution from user-facing display eligibility.

    NEVER silently clips negative OC or invalid pH!
    NEVER invents prediction confidence percentages!
    """
    statuses: list[str] = [
        PolicyStatus.PRODUCTION_SERVING_BLOCKED.value,
        PolicyStatus.EXTERNAL_VALIDATION_REQUIRED.value,
    ]
    suppression_reasons: list[str] = []
    display_eligible = True

    if model_entry.get("research_only"):
        statuses.append(PolicyStatus.RESEARCH_ONLY_MODEL.value)
        display_eligible = False
        suppression_reasons.append("model_marked_research_only")

    try:
        fv = float(raw_value)
    except (TypeError, ValueError):
        statuses.append(PolicyStatus.NUMERICALLY_INVALID_OUTPUT.value)
        return {
            "raw_value_finite": False,
            "public_predicted_value": None,
            "display_eligible": False,
            "policy_statuses": statuses,
            "suppression_reasons": ["non_numeric_output"],
        }

    if not math.isfinite(fv):
        statuses.append(PolicyStatus.NUMERICALLY_INVALID_OUTPUT.value)
        return {
            "raw_value_finite": False,
            "public_predicted_value": None,
            "display_eligible": False,
            "policy_statuses": statuses,
            "suppression_reasons": ["nan_or_infinite_output"],
        }

    lo, hi = MODEL_PHYSICAL_LIMITS[target]
    if fv < lo or fv > hi:
        statuses.append(PolicyStatus.PHYSICALLY_IMPLAUSIBLE_OUTPUT.value)
        display_eligible = False
        suppression_reasons.append(f"{target}_outside_physical_bounds_[{lo},{hi}]")

    if ood_result and ood_result.get("is_ood_flagged"):
        statuses.append(PolicyStatus.OUT_OF_DISTRIBUTION.value)

    if missing_modalities and ("weather" in missing_modalities or "terrain" in missing_modalities):
        statuses.append(PolicyStatus.MISSING_REQUIRED_MODALITY.value)
        display_eligible = False
        suppression_reasons.append("missing_required_static_weather_or_terrain")

    if spatial_statuses and any(s in spatial_statuses for s in ("FIELD_TOO_NARROW", "INSUFFICIENT_NATIVE_PIXEL_SUPPORT")):
        statuses.append(PolicyStatus.UNSUPPORTED_SPATIAL_SUPPORT.value)

    if operational_date_status == "OPERATIONAL_DATE_UNVERIFIED":
        statuses.append(PolicyStatus.OPERATIONAL_DATE_UNVERIFIED.value)

    if display_eligible and PolicyStatus.PHYSICALLY_IMPLAUSIBLE_OUTPUT.value not in statuses:
        statuses.insert(0, PolicyStatus.EXPERIMENTAL_PREDICTION_AVAILABLE.value)

    return {
        "raw_value_finite": True,
        "public_predicted_value": round(fv, 6) if display_eligible else None,
        "display_eligible": display_eligible,
        "policy_statuses": statuses,
        "suppression_reasons": suppression_reasons,
    }


def build_inference_result_record(
    *,
    request_id: str,
    model_entry: dict[str, Any],
    target: str,
    raw_value: Any,
    reference_date: str,
    feature_quality_status: str,
    missing_modalities: list[str],
    ood_result: dict[str, Any],
    spatial_support_status: str,
    operational_date_status: str,
    latency_ms: float,
    provenance_ref: str,
    spatial_statuses_list: list[str] | None = None,
) -> dict[str, Any]:
    """Build strict RFC-8259 JSON inference result (zero raw GPS/paths/targets/confidence %)."""
    safety = evaluate_output_safety(
        raw_value=raw_value,
        target=target,
        model_entry=model_entry,
        ood_result=ood_result,
        spatial_statuses=spatial_statuses_list,
        operational_date_status=operational_date_status,
        missing_modalities=missing_modalities,
    )
    art_hash = str(model_entry.get("artifact_sha256") or "")
    rec = {
        "output_contract_version": OUTPUT_CONTRACT_VERSION,
        "request_id": request_id,
        "inference_engine_version": ENGINE_VERSION,
        "feature_contract_version": model_entry["feature_contract_version"],
        "model_id": model_entry["model_id"],
        "model_artifact_version": "phase6_step8_frozen_v1",
        "model_checksum_sha256_prefix16": art_hash[:16],
        "runtime_id": model_entry["runtime_id"],
        "target_variable": target,
        "predicted_value": safety["public_predicted_value"],
        "output_unit": TARGET_UNITS[target],
        "prediction_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "feature_observation_reference_date": str(reference_date)[:10],
        "input_feature_quality_status": feature_quality_status,
        "missing_modalities": list(missing_modalities),
        "ood_diagnostic_flags": list(ood_result.get("flags", [])),
        "ood_threshold_status": "provisional_dev_derived_not_calibrated_confidence",
        "calibrated_confidence_pct": None,  # NEVER fabricated
        "spatial_support_status": spatial_support_status,
        "operational_date_status": operational_date_status,
        "prediction_policy_statuses": safety["policy_statuses"],
        "display_eligible": safety["display_eligible"],
        "suppression_reasons": safety["suppression_reasons"],
        "scientific_limitations": model_entry["scientific_limitations"],
        "experimental_only": True,
        "production_serving_authorized": False,
        "execution_latency_ms": round(float(latency_ms), 3),
        "provenance_ref": provenance_ref,
    }
    # Assert strict RFC-8259 serializability immediately (rejects NaN / Infinity)
    json.dumps(rec, allow_nan=False)
    return rec
