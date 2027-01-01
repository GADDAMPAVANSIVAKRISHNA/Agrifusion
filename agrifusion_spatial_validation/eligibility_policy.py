"""Deterministic operational spatial + temporal feature eligibility policy (Stage 3D).

Engineering eligibility statuses ONLY — NEVER prediction confidence or agronomic scores.
"""

from __future__ import annotations

from datetime import date, timedelta
from enum import Enum
from typing import Any


class EligibilityStatus(str, Enum):
    SPATIAL_SUPPORT_ACCEPTABLE = "SPATIAL_SUPPORT_ACCEPTABLE"
    SPATIAL_SUPPORT_PARTIAL = "SPATIAL_SUPPORT_PARTIAL"
    FIELD_TOO_NARROW = "FIELD_TOO_NARROW"
    BOUNDARY_CONTAMINATION_RISK = "BOUNDARY_CONTAMINATION_RISK"
    INSUFFICIENT_NATIVE_PIXEL_SUPPORT = "INSUFFICIENT_NATIVE_PIXEL_SUPPORT"
    INCOMPLETE_HISTORICAL_WINDOW = "INCOMPLETE_HISTORICAL_WINDOW"
    WEATHER_PUBLICATION_PENDING = "WEATHER_PUBLICATION_PENDING"
    SATELLITE_QUALITY_INSUFFICIENT = "SATELLITE_QUALITY_INSUFFICIENT"
    OPERATIONAL_DATE_UNVERIFIED = "OPERATIONAL_DATE_UNVERIFIED"
    FEATURE_VALIDATION_READY = "FEATURE_VALIDATION_READY"
    FIELD_VALIDATION_REQUIRED = "FIELD_VALIDATION_REQUIRED"


def evaluate_field_operational_eligibility(
    *,
    requested_ref_date: date,
    latest_eligible_wx_date: date | None,
    latest_eligible_sat_date: date | None,
    wx_90d_coverage_days: int,
    sat_modalities_available: int,
    max_interior_clearance_m: float,
    s2_buf_inside_pct: float,
    landsat_native_tirs_px_equiv: float,
    operational_date_verified: bool = False,
    independent_field_validated: bool = False,
    today: date | None = None,
    era5_lag_days: int = 7,
) -> dict[str, Any]:
    """Return explicit deterministic status list and primary gating outcome."""
    today_d = today or date.today()
    statuses: list[str] = []
    reasons: list[str] = []

    # 1. Spatial support
    if max_interior_clearance_m < 20.0:
        statuses.append(EligibilityStatus.FIELD_TOO_NARROW.value)
        reasons.append(f"max_interior_clearance_{max_interior_clearance_m:.1f}m_lt_20m_research_buffer")
    if s2_buf_inside_pct < 80.0:
        statuses.append(EligibilityStatus.BOUNDARY_CONTAMINATION_RISK.value)
        reasons.append(f"s2_20m_buffer_inside_field_{s2_buf_inside_pct:.1f}pct_lt_80pct")
    if landsat_native_tirs_px_equiv < 1.5:
        statuses.append(EligibilityStatus.INSUFFICIENT_NATIVE_PIXEL_SUPPORT.value)
        reasons.append(f"landsat_native_100m_tirs_equiv_{landsat_native_tirs_px_equiv:.2f}px_lt_1.5")

    if max_interior_clearance_m >= 30.0 and s2_buf_inside_pct >= 95.0 and landsat_native_tirs_px_equiv >= 4.0:
        statuses.append(EligibilityStatus.SPATIAL_SUPPORT_ACCEPTABLE.value)
    else:
        statuses.append(EligibilityStatus.SPATIAL_SUPPORT_PARTIAL.value)

    # 2. Temporal / publication lag
    archive_cutoff = today_d - timedelta(days=era5_lag_days)
    if requested_ref_date > archive_cutoff or latest_eligible_wx_date is None:
        statuses.append(EligibilityStatus.WEATHER_PUBLICATION_PENDING.value)
        reasons.append(f"ref_date_gt_estimated_era5_archive_cutoff_{archive_cutoff.isoformat()}")
    if wx_90d_coverage_days < 90:
        statuses.append(EligibilityStatus.INCOMPLETE_HISTORICAL_WINDOW.value)
        reasons.append(f"weather_90d_days_{wx_90d_coverage_days}_lt_90")
    if sat_modalities_available < 2:
        statuses.append(EligibilityStatus.SATELLITE_QUALITY_INSUFFICIENT.value)
        reasons.append(f"only_{sat_modalities_available}_of_3_satellite_modalities_available")
    if not operational_date_verified:
        statuses.append(EligibilityStatus.OPERATIONAL_DATE_UNVERIFIED.value)
        reasons.append("as_of_publication_timestamps_unavailable_in_archive_metadata")

    # 3. Overall engineering vs scientific validation gates
    if not independent_field_validated:
        statuses.append(EligibilityStatus.FIELD_VALIDATION_REQUIRED.value)

    ready_for_feature_val = (
        EligibilityStatus.WEATHER_PUBLICATION_PENDING.value not in statuses
        and EligibilityStatus.INCOMPLETE_HISTORICAL_WINDOW.value not in statuses
        and wx_90d_coverage_days >= 90
    )
    if ready_for_feature_val:
        statuses.append(EligibilityStatus.FEATURE_VALIDATION_READY.value)

    return {
        "requested_ref_date": requested_ref_date.isoformat(),
        "latest_eligible_wx_date": latest_eligible_wx_date.isoformat() if latest_eligible_wx_date else None,
        "latest_eligible_sat_date": latest_eligible_sat_date.isoformat() if latest_eligible_sat_date else None,
        "estimated_era5_archive_cutoff": archive_cutoff.isoformat(),
        "statuses": statuses,
        "reasons": reasons,
        "ready_for_feature_validation": ready_for_feature_val,
        "ready_for_operational_prediction": False,  # Always False until Gate 7/10/15 pass
        "status_type": "engineering_eligibility_only_not_confidence",
    }
