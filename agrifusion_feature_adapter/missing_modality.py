"""Explicit missing-modality handling & taxonomy (Stage 2D).

Strictly distinguishes:
- DATA_UNAVAILABLE
- VALID_SCIENTIFIC_MISSINGNESS
- UNSUPPORTED_MODEL_INPUT
- PROVIDER_FAILURE
- EXTRAPOLATION_RISK

Never silently fills missing scientific inputs with zeros (zero-fill only allowed
inside frozen masked sequence tensors or explicit frozen imputation).
Never automatically selects fallback models during Phase 8 Step 2.
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class MissingnessCategory(str, Enum):
    DATA_UNAVAILABLE = "DATA_UNAVAILABLE"
    VALID_SCIENTIFIC_MISSINGNESS = "VALID_SCIENTIFIC_MISSINGNESS"
    UNSUPPORTED_MODEL_INPUT = "UNSUPPORTED_MODEL_INPUT"
    PROVIDER_FAILURE = "PROVIDER_FAILURE"
    EXTRAPOLATION_RISK = "EXTRAPOLATION_RISK"


def classify_modality_status(
    *,
    s1_count: int,
    s1_rpc_ok: bool = True,
    s2_count: int,
    s2_raw_overpasses: int | None = None,
    s2_rpc_ok: bool = True,
    ls_count: int,
    ls_raw_overpasses: int | None = None,
    ls_lst_usable: bool = True,
    ls_lst_quality_flag: str = "preserved",
    ls_rpc_ok: bool = True,
    wx_days_90d: int,
    wx_rpc_ok: bool = True,
    ter_available: bool,
    ter_rpc_ok: bool = True,
    ter_ocean_warning: bool = False,
) -> dict[str, Any]:
    """Classify all 10 required missing-modality scenarios transparently."""
    flags: list[dict[str, str]] = []
    missing_modalities: list[str] = []

    if not s1_rpc_ok:
        missing_modalities.append("sentinel1")
        flags.append({"scenario": "missing_sentinel1", "category": MissingnessCategory.PROVIDER_FAILURE.value, "detail": "S1 GEE RPC failure"})
    elif s1_count == 0:
        missing_modalities.append("sentinel1")
        flags.append({"scenario": "missing_sentinel1", "category": MissingnessCategory.VALID_SCIENTIFIC_MISSINGNESS.value, "detail": "No valid same-orbit S1 GRD overpass in 45d"})

    if not s2_rpc_ok:
        missing_modalities.append("sentinel2")
        flags.append({"scenario": "missing_sentinel2", "category": MissingnessCategory.PROVIDER_FAILURE.value, "detail": "S2 GEE RPC failure"})
    elif s2_count == 0:
        missing_modalities.append("sentinel2")
        if s2_raw_overpasses and s2_raw_overpasses > 0:
            flags.append({"scenario": "cloud_covered_sentinel2", "category": MissingnessCategory.VALID_SCIENTIFIC_MISSINGNESS.value, "detail": f"{s2_raw_overpasses} overpasses present, all <25% clear after SCL cloud mask"})
        else:
            flags.append({"scenario": "missing_sentinel2", "category": MissingnessCategory.DATA_UNAVAILABLE.value, "detail": "No S2 SR Harmonized overpasses in 45d"})

    if not ls_rpc_ok:
        missing_modalities.append("landsat")
        flags.append({"scenario": "missing_landsat", "category": MissingnessCategory.PROVIDER_FAILURE.value, "detail": "Landsat GEE RPC failure"})
    elif ls_count == 0:
        missing_modalities.append("landsat")
        if ls_raw_overpasses and ls_raw_overpasses > 0:
            flags.append({"scenario": "cloud_covered_landsat", "category": MissingnessCategory.VALID_SCIENTIFIC_MISSINGNESS.value, "detail": f"{ls_raw_overpasses} overpasses present, all filtered by QA_PIXEL/QA_RADSAT"})
        else:
            flags.append({"scenario": "missing_landsat", "category": MissingnessCategory.DATA_UNAVAILABLE.value, "detail": "No Landsat 8/9 overpasses in 60d"})
    elif not ls_lst_usable:
        flags.append({"scenario": "missing_thermal_data", "category": MissingnessCategory.VALID_SCIENTIFIC_MISSINGNESS.value, "detail": f"Optical reflectance present, thermal LST unavailable/quarantined ({ls_lst_quality_flag})"})

    if s1_count == 0 and s2_count == 0 and ls_count == 0:
        flags.append({"scenario": "missing_all_satellite_modalities", "category": MissingnessCategory.EXTRAPOLATION_RISK.value, "detail": "Zero satellite observations across S1, S2, and Landsat"})

    if not wx_rpc_ok:
        missing_modalities.append("weather")
        flags.append({"scenario": "incomplete_weather_history", "category": MissingnessCategory.PROVIDER_FAILURE.value, "detail": "ERA5-Land RPC failure"})
    elif wx_days_90d == 0:
        missing_modalities.append("weather")
        flags.append({"scenario": "incomplete_weather_history", "category": MissingnessCategory.UNSUPPORTED_MODEL_INPUT.value, "detail": "Zero ERA5-Land daily records available (0/90)"})
    elif wx_days_90d < 90:
        flags.append({"scenario": "insufficient_historical_coverage", "category": MissingnessCategory.EXTRAPOLATION_RISK.value, "detail": f"Partial ERA5-Land 90d history ({wx_days_90d}/90 days)"})

    if not ter_rpc_ok:
        missing_modalities.append("terrain")
        flags.append({"scenario": "missing_terrain_data", "category": MissingnessCategory.PROVIDER_FAILURE.value, "detail": "DEM/MERIT RPC failure"})
    elif not ter_available:
        missing_modalities.append("terrain")
        flags.append({"scenario": "missing_terrain_data", "category": MissingnessCategory.UNSUPPORTED_MODEL_INPUT.value, "detail": "Copernicus DEM elevation nodata"})
    elif ter_ocean_warning:
        flags.append({"scenario": "ocean_or_coastal_fallback_terrain", "category": MissingnessCategory.EXTRAPOLATION_RISK.value, "detail": "Elevation=0.0 m with MERIT Hydro upa fallback (likely water pixel)"})

    if 0 < s2_count <= 2 or 0 < ls_count <= 1:
        flags.append({"scenario": "partially_valid_temporal_sequences", "category": MissingnessCategory.EXTRAPOLATION_RISK.value, "detail": f"Sparse temporal sequence (S1={s1_count}, S2={s2_count}, LS={ls_count})"})

    return {
        "missing_modalities": missing_modalities,
        "flags": flags,
        "all_5_modalities_present": len(missing_modalities) == 0,
        "static_wx_ter_usable": wx_rpc_ok and wx_days_90d > 0 and ter_rpc_ok and ter_available,
        "auto_fallback_performed": False,  # Strictly forbidden in Phase 8 Step 2
    }
