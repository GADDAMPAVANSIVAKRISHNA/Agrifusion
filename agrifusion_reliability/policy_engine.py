"""Composite 7-pillar reliability decision policy engine (Stage 5B).

Maps verified diagnostics into deterministic reliability display tiers:
  - WITHHELD_UNRELIABLE
  - RESEARCH_ONLY_SUPPRESSED
  - EXPERIMENTAL_LOW_RELIABILITY
  - EXPERIMENTAL_CAUTION
  - EXPERIMENTAL_ELIGIBLE

NEVER produces PRODUCTION_APPROVED, calibrated confidence %, or silently clips negative OC.
"""

from __future__ import annotations

import json
import math
from typing import Any

from agrifusion_inference_engine.registry import MODEL_PHYSICAL_LIMITS, TARGET_UNITS

from . import RELIABILITY_CONTRACT_VERSION
from .contracts import (
    DEFAULT_POLICY_RULES,
    PHASE7_AGGREGATE_CONTEXT,
    CalibrationStatus,
    ReliabilityTier,
    sanitize_rfc8259,
)


def evaluate_composite_reliability(
    *,
    request_id: str,
    model_entry: dict[str, Any],
    target: str,
    raw_value: Any,
    feature_readiness: dict[str, Any],
    temporal_usability: dict[str, Any],
    spatial_compatibility: dict[str, Any],
    ood_diagnostics: dict[str, Any],
    stability_summary: dict[str, Any] | None = None,
    disagreement_summary: dict[str, Any] | None = None,
    operational_date_status: str = "LEGACY_RESEARCH_OFFLINE_FIXTURE",
    provenance_ref: str = "",
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble strict RFC-8259 reliability decision record for one prediction head."""
    r = rules or DEFAULT_POLICY_RULES
    flags: list[str] = []
    suppression_reasons: list[str] = []

    for src in (feature_readiness, temporal_usability, spatial_compatibility, ood_diagnostics):
        for fl in src.get("flags", []):
            if fl not in flags:
                flags.append(fl)
    if operational_date_status == "OPERATIONAL_DATE_UNVERIFIED" and "OPERATIONAL_DATE_UNVERIFIED" not in flags:
        flags.append("OPERATIONAL_DATE_UNVERIFIED")

    # Output numerical & physical validation (never silently clips negative OC!)
    finite = False
    fv: float | None = None
    try:
        cand = float(raw_value)
        if math.isfinite(cand):
            finite = True
            fv = cand
    except (TypeError, ValueError):
        finite = False

    if not finite or fv is None:
        flags.append("NUMERICALLY_INVALID_OUTPUT")
        suppression_reasons.append("non_finite_or_non_numeric_output")
    else:
        lo, hi = MODEL_PHYSICAL_LIMITS[target]
        if fv < lo or fv > hi:
            flags.append("PHYSICALLY_IMPLAUSIBLE_OUTPUT")
            suppression_reasons.append(f"{target}_outside_physical_bounds_[{lo},{hi}]")

    # Stability & disagreement triggers (provisional engineering flags)
    if stability_summary and stability_summary.get("max_abs_delta") is not None:
        sd = float(stability_summary["max_abs_delta"])
        if sd >= float(r["stability_delta_low_rel"][target]):
            flags.append("HIGH_PERTURBATION_SENSITIVITY")
        elif sd >= float(r["stability_delta_caution"][target]):
            flags.append("ELEVATED_PERTURBATION_SENSITIVITY")

    if disagreement_summary and disagreement_summary.get("disagreement_range") is not None:
        dr = float(disagreement_summary["disagreement_range"])
        if dr >= float(r["disagreement_low_rel"][target]):
            flags.append("HIGH_CROSS_MODEL_DISAGREEMENT")
        elif dr >= float(r["disagreement_caution"][target]):
            flags.append("MODERATE_CROSS_MODEL_DISAGREEMENT")
        if disagreement_summary.get("physical_bound_conflict"):
            flags.append("CROSS_MODEL_PHYSICAL_CONFLICT")

    # Inherent scientific caveat for organic carbon dispersion collapse
    if target == "oc_pct_clean":
        flags.append("OC_VARIANCE_COMPRESSION_CAVEAT")

    # Hard withhold / suppression check
    hard_hits = [fl for fl in flags if fl in set(r["hard_withhold_triggers"])]
    if "MISSING_REQUIRED_MODALITY" in hard_hits:
        suppression_reasons.append("missing_required_weather_or_terrain_modality")
    if "EXCESSIVE_MISSINGNESS" in hard_hits:
        suppression_reasons.append("feature_missingness_at_or_above_50_pct")
    if "INVALID_FEATURE_SCHEMA" in hard_hits:
        suppression_reasons.append("infinite_or_invalid_input_features")

    research_only = bool(model_entry.get("research_only"))
    if research_only:
        flags.append("RESEARCH_ONLY_MODEL")
        suppression_reasons.append("model_marked_research_only_tier3")

    if hard_hits:
        tier = ReliabilityTier.WITHHELD_UNRELIABLE.value
        display_eligible = False
        public_val = None
    elif research_only:
        tier = ReliabilityTier.RESEARCH_ONLY_SUPPRESSED.value
        display_eligible = False
        public_val = None
    else:
        display_eligible = True
        public_val = round(fv, 6) if fv is not None else None
        severe_cautions = {
            "UNSUITABLE_SPATIAL_SUPPORT",
            "GEOGRAPHIC_EXTRAPOLATION",
            "HIGH_PERTURBATION_SENSITIVITY",
            "HIGH_CROSS_MODEL_DISAGREEMENT",
            "CROSS_MODEL_PHYSICAL_CONFLICT",
            "OUT_OF_DISTRIBUTION_MULTIVARIATE",
            "OUT_OF_DISTRIBUTION_UNIVARIATE",
            "LANDSAT_THERMAL_UNUSABLE",
            "FUTURE_OBSERVATION_DETECTED",
        }
        moderate_cautions = {
            "OUT_OF_DISTRIBUTION_PCA_RECON",
            "OUTSIDE_TRAIN_ENVELOPE",
            "UNSEEN_CATEGORY",
            "PARTIAL_MISSING_SATELLITE_MODALITY",
            "SPARSE_TEMPORAL_SEQUENCE",
            "STALE_SATELLITE_OBSERVATION",
            "OPERATIONAL_DATE_UNVERIFIED",
            "PARTIAL_NATIVE_PIXEL_SUPPORT",
            "MODERATE_MISSINGNESS",
            "ELEVATED_PERTURBATION_SENSITIVITY",
            "MODERATE_CROSS_MODEL_DISAGREEMENT",
        }
        n_sev = sum(1 for fl in flags if fl in severe_cautions)
        n_mod = sum(1 for fl in flags if fl in moderate_cautions)
        if n_sev >= 2 or "FUTURE_OBSERVATION_DETECTED" in flags:
            tier = ReliabilityTier.EXPERIMENTAL_LOW_RELIABILITY.value
        elif n_sev == 1 or n_mod >= 1:
            tier = ReliabilityTier.EXPERIMENTAL_CAUTION.value
        else:
            tier = ReliabilityTier.EXPERIMENTAL_ELIGIBLE.value

    record = {
        "reliability_contract_version": RELIABILITY_CONTRACT_VERSION,
        "request_id": request_id,
        "model_id": model_entry["model_id"],
        "target_variable": target,
        "output_unit": TARGET_UNITS[target],
        "raw_predicted_value_available": finite,
        "public_predicted_value": public_val,
        "display_eligible": display_eligible,
        "reliability_tier": tier,
        "reliability_flags": sorted(set(flags)),
        "suppression_reasons": sorted(set(suppression_reasons)),
        "feature_readiness": feature_readiness,
        "temporal_usability": temporal_usability,
        "spatial_compatibility": spatial_compatibility,
        "ood_diagnostics": ood_diagnostics,
        "stability_summary": stability_summary,
        "disagreement_summary": disagreement_summary,
        "calibration_status": CalibrationStatus.CALIBRATION_UNAVAILABLE_BLOCKED.value,
        "calibrated_prediction_interval": None,
        "calibrated_confidence_pct": None,
        "scientific_context": PHASE7_AGGREGATE_CONTEXT[target],
        "production_serving_authorized": False,
        "provenance_ref": provenance_ref,
    }
    clean = sanitize_rfc8259(record)
    json.dumps(clean, allow_nan=False)
    return clean
