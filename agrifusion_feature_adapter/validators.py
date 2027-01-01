"""Request, coordinate, reference-date, and temporal data availability validation (Stage 2A)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from typing import Any


class AvailabilityStatus(str, Enum):
    READY_FOR_FEATURE_VALIDATION = "READY_FOR_FEATURE_VALIDATION"
    INCOMPLETE_HISTORY = "INCOMPLETE_HISTORY"
    WEATHER_NOT_AVAILABLE = "WEATHER_NOT_AVAILABLE"
    SATELLITE_NOT_AVAILABLE = "SATELLITE_NOT_AVAILABLE"
    UNSUPPORTED_REFERENCE_DATE = "UNSUPPORTED_REFERENCE_DATE"
    SOURCE_ERROR = "SOURCE_ERROR"
    AUTHENTICATION_REQUIRED = "AUTHENTICATION_REQUIRED"
    QUALITY_CHECK_FAILED = "QUALITY_CHECK_FAILED"


class ReferenceDateMode(str, Enum):
    LEGACY_RESEARCH = "legacy_research"
    OPERATIONAL_STRICT = "operational_strict"


# Scientifically documented modality coverage & latency constants
MODALITY_AVAILABILITY_SPECS: dict[str, dict[str, Any]] = {
    "sentinel1": {
        "asset_id": "COPERNICUS/S1_GRD_FLOAT",
        "earliest_date": date(2014, 10, 3),
        "lookback_days": 45,
        "typical_lag_days": 2,
        "revisit_days": "6-12 days (Sentinel-1B failure increased effective revisit to ~12d over parts of India 2022-2024)",
    },
    "sentinel2": {
        "asset_id": "COPERNICUS/S2_SR_HARMONIZED",
        "earliest_date": date(2017, 3, 28),
        "lookback_days": 45,
        "typical_lag_days": 3,
        "revisit_days": "5 days (optical; cloud-dependent)",
    },
    "landsat": {
        "asset_id": "LANDSAT/LC08/C02/T1_L2 + LANDSAT/LC09/C02/T1_L2",
        "earliest_date": date(2013, 4, 11),
        "lookback_days": 60,
        "typical_lag_days": 10,
        "revisit_days": "8 days combined (L8+L9; optical/thermal cloud-dependent)",
    },
    "weather": {
        "asset_id": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "earliest_date": date(1950, 1, 2),
        "lookback_days": 90,
        "typical_lag_days": 7,
        "revisit_days": "Daily aggregate (~0.1 deg, 11,132 m; 5-7 day archive lag)",
    },
    "terrain": {
        "asset_id": "COPERNICUS/DEM/GLO30_2024_1 + MERIT/Hydro/v1_0_1",
        "earliest_date": None,
        "lookback_days": 0,
        "typical_lag_days": 0,
        "revisit_days": "Static (2011-2015 TanDEM-X epoch / MERIT Hydro)",
    },
}

# Earliest date where ALL 5 modalities satisfy full lookback window
ALL_MODALITIES_EARLIEST_VALID_REF = date(2017, 5, 12)  # S2 2017-03-28 + 45 days

# Bounding box for India advisory check (not a hard blocker for valid WGS84 coordinates)
INDIA_BBOX = {"lat_min": 6.4, "lat_max": 37.6, "lon_min": 68.0, "lon_max": 97.6}


class FeatureRequestError(ValueError):
    """Raised on malformed feature requests."""


@dataclass(frozen=True)
class FeatureRequest:
    request_id: str  # Non-sensitive opaque ID (never raw GPS)
    latitude: float
    longitude: float
    reference_date: date
    mode: ReferenceDateMode = ReferenceDateMode.LEGACY_RESEARCH
    require_all_modalities: bool = False
    is_research_dev_fixture: bool = False


def validate_location(lat: float, lon: float) -> dict[str, Any]:
    """Validate WGS84 coordinate bounds and emit geographic domain advisories."""
    if not (isinstance(lat, (int, float)) and isinstance(lon, (int, float))):
        raise FeatureRequestError("Latitude and longitude must be numeric")
    lat_f, lon_f = float(lat), float(lon)
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        raise FeatureRequestError("Latitude and longitude must be finite")
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        raise FeatureRequestError(f"Coordinates out of WGS84 bounds: ({lat_f}, {lon_f})")

    in_india_bbox = (
        INDIA_BBOX["lat_min"] <= lat_f <= INDIA_BBOX["lat_max"]
        and INDIA_BBOX["lon_min"] <= lon_f <= INDIA_BBOX["lon_max"]
    )
    return {
        "valid": True,
        "in_india_advisory_bbox": in_india_bbox,
        "extrapolation_warning": (
            None if in_india_bbox else "outside_india_training_bounding_box"
        ),
    }


def validate_reference_date(
    ref_date: date | str,
    *,
    mode: ReferenceDateMode = ReferenceDateMode.LEGACY_RESEARCH,
    latest_verified_archive_date: date | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Validate historical reference date against modality start dates and archive lag."""
    rd = date.fromisoformat(ref_date[:10]) if isinstance(ref_date, str) else ref_date
    today_d = today or date.today()

    if rd > today_d:
        return {
            "status": AvailabilityStatus.UNSUPPORTED_REFERENCE_DATE.value,
            "reference_date": rd.isoformat(),
            "mode": mode.value,
            "reason": f"future_reference_date:{rd.isoformat()}_gt_{today_d.isoformat()}",
            "supported": False,
        }

    # Operational lag check: ERA5-Land lags ~5-7 days
    est_archive_cutoff = latest_verified_archive_date or (today_d - timedelta(days=7))
    if mode == ReferenceDateMode.OPERATIONAL_STRICT and rd > est_archive_cutoff:
        return {
            "status": AvailabilityStatus.WEATHER_NOT_AVAILABLE.value,
            "reference_date": rd.isoformat(),
            "mode": mode.value,
            "estimated_latest_era5_archive_date": est_archive_cutoff.isoformat(),
            "reason": "reference_date_within_era5_land_reanalysis_publication_lag_no_forecast_substitution",
            "supported": False,
        }

    if rd < ALL_MODALITIES_EARLIEST_VALID_REF:
        return {
            "status": AvailabilityStatus.INCOMPLETE_HISTORY.value,
            "reference_date": rd.isoformat(),
            "mode": mode.value,
            "earliest_all_modalities_ref_date": ALL_MODALITIES_EARLIEST_VALID_REF.isoformat(),
            "reason": "sentinel2_45d_lookback_incomplete_before_2017_05_12",
            "supported": rd >= date(1950, 4, 2),
        }

    return {
        "status": AvailabilityStatus.READY_FOR_FEATURE_VALIDATION.value,
        "reference_date": rd.isoformat(),
        "mode": mode.value,
        "estimated_latest_era5_archive_date": est_archive_cutoff.isoformat(),
        "supported": True,
        "operational_mode_approved_for_serving": False,
        "window_policy_note": (
            "legacy_research uses inclusive [ref-(W-1), ref] / [ref-lookback, ref] matching frozen Phase 5-7 training; "
            "operational_strict uses completed historical observations only (unapproved for serving until evaluated)."
        ),
    }


def validate_feature_request(req: FeatureRequest, *, latest_verified_archive_date: date | None = None) -> dict[str, Any]:
    """Validate full FeatureRequest (non-sensitive summary — never echoes raw GPS)."""
    if not req.request_id or not isinstance(req.request_id, str):
        raise FeatureRequestError("Non-empty opaque request_id required")
    loc_check = validate_location(req.latitude, req.longitude)
    date_check = validate_reference_date(
        req.reference_date,
        mode=req.mode,
        latest_verified_archive_date=latest_verified_archive_date,
    )
    return {
        "request_id": req.request_id,
        "location_validation": loc_check,
        "date_validation": date_check,
        "overall_status": date_check["status"],
    }


def evaluate_modality_availability(
    *,
    wx_days_90d: int,
    wx_rpc_ok: bool = True,
    s1_count: int,
    s2_count: int,
    ls_count: int,
    ter_available: bool,
    sat_rpc_ok: bool = True,
    auth_ok: bool = True,
    ref_date_validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify overall feature extraction availability without inventing missing data."""
    if not auth_ok:
        return {"status": AvailabilityStatus.AUTHENTICATION_REQUIRED.value, "reason": "gee_auth_unavailable"}
    if ref_date_validation and ref_date_validation.get("status") in {
        AvailabilityStatus.UNSUPPORTED_REFERENCE_DATE.value,
        AvailabilityStatus.WEATHER_NOT_AVAILABLE.value,
    }:
        return {"status": ref_date_validation["status"], "reason": ref_date_validation["reason"]}
    if not wx_rpc_ok or not sat_rpc_ok:
        return {"status": AvailabilityStatus.SOURCE_ERROR.value, "reason": "upstream_provider_rpc_failure"}
    if wx_days_90d == 0:
        return {"status": AvailabilityStatus.WEATHER_NOT_AVAILABLE.value, "reason": "no_era5_land_days_in_90d"}
    if not ter_available:
        return {"status": AvailabilityStatus.QUALITY_CHECK_FAILED.value, "reason": "terrain_dem_nodata"}
    if wx_days_90d < 90:
        return {"status": AvailabilityStatus.INCOMPLETE_HISTORY.value, "reason": f"era5_90d_coverage_{wx_days_90d}_of_90"}
    if s1_count == 0 and s2_count == 0 and ls_count == 0:
        return {"status": AvailabilityStatus.SATELLITE_NOT_AVAILABLE.value, "reason": "zero_valid_satellite_scenes_all_3_sensors"}
    return {"status": AvailabilityStatus.READY_FOR_FEATURE_VALIDATION.value, "reason": "ready"}
