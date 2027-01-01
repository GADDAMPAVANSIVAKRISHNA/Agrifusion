"""Training-compatible Copernicus DEM + MERIT Hydro terrain adapter (10 predictors, Stage 2B).

Explicitly refuses to silently substitute the production 3 km x 3 km D8 TWI proxy
for authoritative `MERIT/Hydro/v1_0_1` upstream-area (`upa`) TWI without demonstrated equivalence.
"""

from __future__ import annotations

import math
from typing import Any

TERRAIN_DEM_ASSET_ID = "COPERNICUS/DEM/GLO30_2024_1"
TERRAIN_HYDRO_ASSET_ID = "MERIT/Hydro/v1_0_1"
TERRAIN_BUFFER_M = 45
TERRAIN_CANONICAL_SCALE_M = 30.0
MERIT_UPA_FALLBACK_KM2 = 0.0081  # Exact Phase 5/7 fallback = 1 pixel (90 m x 90 m) in km^2
MERIT_CELL_WIDTH_M = 90.0
MIN_TAN_SLOPE = 0.005

TERRAIN_10_PREDICTORS: tuple[str, ...] = (
    "ter_aspect_deg",
    "ter_eastness",
    "ter_elevation_m",
    "ter_landform_class",
    "ter_northness",
    "ter_profile_curvature",
    "ter_slope_deg",
    "ter_tpi_150m",
    "ter_tri_m",
    "ter_twi_mean",
)

VALID_TERRAIN_LANDFORMS: tuple[str, ...] = (
    "flat_plain_or_low_relief",
    "gentle_undulation",
    "ridge_or_upland_crest",
    "valley_or_concavity",
    "moderate_to_steep_slope",
)


class TerrainSourceMismatchError(ValueError):
    """Raised when unvalidated proxy TWI (e.g. local D8 3km proxy) is passed as MERIT Hydro TWI."""


def classify_landform(slope_deg: float | None, tpi_150m: float | None) -> str | None:
    """Exact Phase 5/7 deterministic landform classification rule."""
    if slope_deg is None or not math.isfinite(slope_deg):
        return None
    if slope_deg < 1.5:
        return "flat_plain_or_low_relief"
    if tpi_150m is not None and math.isfinite(tpi_150m) and tpi_150m <= -2.0:
        return "valley_or_concavity"
    if tpi_150m is not None and math.isfinite(tpi_150m) and tpi_150m >= 2.0:
        return "ridge_or_upland_crest"
    if slope_deg >= 5.0:
        return "moderate_to_steep_slope"
    return "gentle_undulation"


def compute_merit_twi(upa_km2: float | None, slope_deg: float | None) -> tuple[float | None, bool]:
    """Compute MERIT Hydro TWI = ln((upa * 1e6 / 90) / max(tan(slope_rad), 0.005)).

    Returns `(twi_value, used_fallback_flag)`.
    """
    used_fallback = upa_km2 is None or not math.isfinite(float(upa_km2))
    eff_upa = MERIT_UPA_FALLBACK_KM2 if used_fallback else float(upa_km2)
    if slope_deg is None or not math.isfinite(float(slope_deg)):
        return None, used_fallback
    upa_m2 = eff_upa * 1e6
    sca = upa_m2 / MERIT_CELL_WIDTH_M
    tan_b = max(math.tan(math.radians(float(slope_deg))), MIN_TAN_SLOPE)
    return round(math.log(sca / tan_b), 2), used_fallback


def build_terrain_10_features(
    raw_ter: dict[str, Any],
    *,
    twi_source: str = "MERIT/Hydro/v1_0_1",
    allow_d8_proxy: bool = False,
) -> dict[str, Any]:
    """Normalize raw GEE terrain reducer dict into all 10 approved predictors + metadata."""
    if twi_source != TERRAIN_HYDRO_ASSET_ID and not allow_d8_proxy:
        raise TerrainSourceMismatchError(
            f"Refusing to substitute twi_source={twi_source!r} for authoritative {TERRAIN_HYDRO_ASSET_ID!r} "
            "without demonstrated equivalence."
        )

    def _r(val: Any, nd: int) -> float | None:
        if val is None:
            return None
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return round(f, nd) if math.isfinite(f) else None

    elev = _r(raw_ter.get("elev") if "elev" in raw_ter else raw_ter.get("ter_elevation_m"), 2)
    ter_avail = elev is not None
    slope_v = _r(raw_ter.get("slope_deg") if "slope_deg" in raw_ter else raw_ter.get("ter_slope_deg"), 2)
    aspect_v = _r(raw_ter.get("aspect_deg") if "aspect_deg" in raw_ter else raw_ter.get("ter_aspect_deg"), 1)
    north_v = _r(raw_ter.get("northness") if "northness" in raw_ter else raw_ter.get("ter_northness"), 3)
    east_v = _r(raw_ter.get("eastness") if "eastness" in raw_ter else raw_ter.get("ter_eastness"), 3)
    tri_v = _r(raw_ter.get("tri_m") if "tri_m" in raw_ter else raw_ter.get("ter_tri_m"), 2)
    tpi_v = _r(raw_ter.get("tpi_150m") if "tpi_150m" in raw_ter else raw_ter.get("ter_tpi_150m"), 2)
    curv_v = _r(raw_ter.get("prof_curv") if "prof_curv" in raw_ter else raw_ter.get("ter_profile_curvature"), 3)
    twi_v = _r(raw_ter.get("twi_mean") if "twi_mean" in raw_ter else raw_ter.get("ter_twi_mean"), 2)

    if twi_v is None and "upa_km2" in raw_ter:
        twi_v, merit_fallback = compute_merit_twi(raw_ter.get("upa_km2"), slope_v)
    else:
        merit_fallback = bool(twi_v == 9.8 and (elev is not None and elev == 0.0))

    landform_v = classify_landform(slope_v, tpi_v) if ter_avail else None

    predictors = {
        "ter_aspect_deg": aspect_v,
        "ter_eastness": east_v,
        "ter_elevation_m": elev,
        "ter_landform_class": landform_v,
        "ter_northness": north_v,
        "ter_profile_curvature": curv_v,
        "ter_slope_deg": slope_v,
        "ter_tpi_150m": tpi_v,
        "ter_tri_m": tri_v,
        "ter_twi_mean": twi_v,
    }
    metadata = {
        "mod_terrain_dem": ter_avail,
        "ter_source": f"{TERRAIN_DEM_ASSET_ID}+{twi_source}",
        "merit_upa_fallback_suspected": merit_fallback,
        "ocean_zero_elev_warning": bool(elev is not None and elev == 0.0 and merit_fallback),
        "ter_status_or_reason": "available" if ter_avail else "dem_nodata",
    }
    return {"predictors": predictors, "metadata": metadata}
