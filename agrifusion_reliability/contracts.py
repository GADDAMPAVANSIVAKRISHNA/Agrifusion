"""Versioned contracts, reliability tiers & strict RFC-8259 JSON helpers (Stage 5A)."""

from __future__ import annotations

import json
import math
from enum import Enum
from pathlib import Path
from typing import Any

from . import CALIBRATION_FRAMEWORK_VERSION, RELIABILITY_CONTRACT_VERSION, RELIABILITY_VERSION


class ReliabilityTier(str, Enum):
    """Engineering reliability display tiers (NEVER calibrated confidence % or prod approval)."""

    WITHHELD_UNRELIABLE = "WITHHELD_UNRELIABLE"
    RESEARCH_ONLY_SUPPRESSED = "RESEARCH_ONLY_SUPPRESSED"
    EXPERIMENTAL_LOW_RELIABILITY = "EXPERIMENTAL_LOW_RELIABILITY"
    EXPERIMENTAL_CAUTION = "EXPERIMENTAL_CAUTION"
    EXPERIMENTAL_ELIGIBLE = "EXPERIMENTAL_ELIGIBLE"


class CalibrationStatus(str, Enum):
    CALIBRATION_UNAVAILABLE_BLOCKED = "CALIBRATION_UNAVAILABLE_BLOCKED"
    SYNTHETIC_FRAMEWORK_TEST_ONLY = "SYNTHETIC_FRAMEWORK_TEST_ONLY"


class SpatialCompatibilityTier(str, Enum):
    NOT_EVALUATED_POINT_FIXTURE = "NOT_EVALUATED_POINT_FIXTURE"
    COMPATIBLE_INTERIOR_ANCHORED = "COMPATIBLE_INTERIOR_ANCHORED"
    PARTIAL_NATIVE_PIXEL_LIMIT = "PARTIAL_NATIVE_PIXEL_LIMIT"
    UNSUITABLE_BOUNDARY_OR_NARROW = "UNSUITABLE_BOUNDARY_OR_NARROW"


# Authoritative scientific ceilings drawn strictly from aggregate Phase 7 reports
# (NOT prediction intervals — population context only!).
PHASE7_AGGREGATE_CONTEXT: dict[str, dict[str, Any]] = {
    "ph_clean": {
        "unit": "pH units (method ratio unspecified in SHC source)",
        "cohort_a_n": 948,
        "cohort_a_blocks": 59,
        "cohort_a_mae_range": [0.543347, 0.618444],
        "cohort_a_eq_block_mae_range": [0.729054, 0.778523],
        "cohort_a_r2_range": [0.452730, 0.601907],
        "extreme_bias_warning": "Acidic (<6.0) overpredicted (+0.13 to +0.55); alkaline (>7.5) underpredicted (-0.50 to -0.53).",
        "spatial_autocorrelation_note": "Positive residual Moran's I persists (sample-level 0.5625-0.6392, p=0.001).",
    },
    "oc_pct_clean": {
        "unit": "% OC (organic carbon percentage points; NOT carbon stock t/ha)",
        "cohort_a_n": 948,
        "cohort_a_blocks": 59,
        "cohort_a_mae_range": [0.294027, 0.330880],
        "cohort_a_eq_block_mae_range": [0.328902, 0.401415],
        "cohort_a_r2_range": [0.093814, 0.219204],
        "all_r2_ci95_include_zero": True,
        "dispersion_collapse_ratio": [0.3497, 0.4885],
        "extreme_bias_warning": "High-OC (>0.75% / >=1.00%) severely underpredicted (-0.26 to -0.36 / -0.80 to -0.88 pp); Low-OC (<0.40%) overpredicted (+0.31 to +0.44 pp).",
        "spatial_autocorrelation_note": "Positive residual Moran's I persists (sample-level 0.7182-0.8086, p=0.001).",
    },
}

DEFAULT_POLICY_RULES: dict[str, Any] = {
    "policy_version": RELIABILITY_CONTRACT_VERSION,
    "threshold_status": "provisional_dev_derived_not_calibrated_confidence",
    "univariate_z_threshold": 5.0,
    "mahalanobis_flag_percentile": 99.0,
    "pca_recon_flag_percentile": 99.0,
    "excessive_missing_pct": 50.0,
    "caution_missing_pct": 20.0,
    "min_seq_obs_caution": {"s1": 2, "s2": 2, "ls": 2},
    "max_days_before_ref_caution": {"s1": 30.0, "s2": 30.0, "ls": 45.0},
    "psi_thresholds": {"minor_shift": 0.10, "major_shift": 0.25},
    "ks_thresholds": {"minor_shift": 0.10, "major_shift": 0.20},
    "smd_thresholds": {"minor_shift": 0.10, "major_shift": 0.25},
    "disagreement_caution": {"ph_clean": 0.35, "oc_pct_clean": 0.15},
    "disagreement_low_rel": {"ph_clean": 0.65, "oc_pct_clean": 0.30},
    "stability_delta_caution": {"ph_clean": 0.10, "oc_pct_clean": 0.05},
    "stability_delta_low_rel": {"ph_clean": 0.25, "oc_pct_clean": 0.12},
    "min_spatial_clearance_m": 10.0,
    "min_native_tirs_pixels_acceptable": 1.5,
    "hard_withhold_triggers": [
        "MODEL_ARTIFACT_INVALID",
        "INCOMPATIBLE_RUNTIME",
        "INVALID_FEATURE_SCHEMA",
        "MISSING_REQUIRED_MODALITY",
        "NUMERICALLY_INVALID_OUTPUT",
        "PHYSICALLY_IMPLAUSIBLE_OUTPUT",
        "EXCESSIVE_MISSINGNESS",
        "PHYSICAL_RANGE_VIOLATION",
    ],
    "caution_triggers": [
        "OUT_OF_DISTRIBUTION_UNIVARIATE",
        "OUT_OF_DISTRIBUTION_MULTIVARIATE",
        "OUT_OF_DISTRIBUTION_PCA_RECON",
        "OUTSIDE_TRAIN_ENVELOPE",
        "UNSEEN_CATEGORY",
        "GEOGRAPHIC_EXTRAPOLATION",
        "PARTIAL_MISSING_SATELLITE_MODALITY",
        "SPARSE_TEMPORAL_SEQUENCE",
        "STALE_SATELLITE_OBSERVATION",
        "OPERATIONAL_DATE_UNVERIFIED",
        "PARTIAL_NATIVE_PIXEL_SUPPORT",
        "UNSUITABLE_SPATIAL_SUPPORT",
        "HIGH_CROSS_MODEL_DISAGREEMENT",
        "ELEVATED_PERTURBATION_SENSITIVITY",
        "OC_VARIANCE_COMPRESSION_CAVEAT",
    ],
}


def sanitize_rfc8259(obj: Any) -> Any:
    """Recursively convert non-finite floats to None and verify clean JSON types."""
    if isinstance(obj, dict):
        return {str(k): sanitize_rfc8259(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_rfc8259(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Enum):
        return obj.value
    return obj


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_rfc8259(payload)
    path.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_reliability_contract() -> dict[str, Any]:
    """Return authoritative versioned contract for Phase 8 Step 5 reliability outputs."""
    return {
        "contract_version": RELIABILITY_CONTRACT_VERSION,
        "reliability_package_version": RELIABILITY_VERSION,
        "calibration_framework_version": CALIBRATION_FRAMEWORK_VERSION,
        "strict_rfc8259_json": True,
        "production_serving_authorized": False,
        "calibrated_confidence_supported": False,
        "calibrated_prediction_intervals_supported": False,
        "calibration_status": CalibrationStatus.CALIBRATION_UNAVAILABLE_BLOCKED.value,
        "reliability_tiers": [t.value for t in ReliabilityTier],
        "distinction_statement": (
            "Engineering reliability diagnostics (input completeness, OOD distance, perturbation stability, "
            "cross-model disagreement, spatial support) are NOT statistically calibrated prediction intervals "
            "or probabilities of correctness."
        ),
        "required_record_fields": [
            "reliability_contract_version",
            "request_id",
            "model_id",
            "target_variable",
            "output_unit",
            "raw_predicted_value_available",
            "public_predicted_value",
            "display_eligible",
            "reliability_tier",
            "reliability_flags",
            "suppression_reasons",
            "feature_readiness",
            "temporal_usability",
            "spatial_compatibility",
            "ood_diagnostics",
            "stability_summary",
            "disagreement_summary",
            "calibration_status",
            "calibrated_prediction_interval",
            "calibrated_confidence_pct",
            "scientific_context",
            "production_serving_authorized",
            "provenance_ref",
        ],
        "prohibited_fields": [
            "raw_gps",
            "sample_uid",
            "owner_info",
            "credentials",
            "internal_paths",
            "calibrated_confidence_pct!=null",
            "calibrated_prediction_interval!=null_while_gate10_blocked",
            "production_serving_authorized==true",
        ],
    }
