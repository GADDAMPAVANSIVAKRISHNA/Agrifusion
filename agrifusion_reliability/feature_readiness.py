"""Model-specific feature readiness, temporal sequence usability & spatial compatibility (Stage 5B)."""

from __future__ import annotations

import math
from typing import Any

from agrifusion_feature_adapter.sequence_builder import LS_LST_PHYSICAL_MIN_C, SENSOR_CAPS, safe_json_list

from .contracts import DEFAULT_POLICY_RULES, SpatialCompatibilityTier


def assess_feature_readiness(
    row_dict: dict[str, Any],
    *,
    required_cols: list[str],
    modality_map: dict[str, str],
    uses_sequences: bool = False,
    sequence_record: dict[str, Any] | None = None,
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check model-specific completeness, modality coverage & infinite values."""
    r = rules or DEFAULT_POLICY_RULES
    missing_cols: list[str] = []
    inf_cols: list[str] = []
    by_mod_present: dict[str, int] = {}
    by_mod_total: dict[str, int] = {}

    for col in required_cols:
        mod = modality_map[col]
        by_mod_total[mod] = by_mod_total.get(mod, 0) + 1
        val = row_dict.get(col)
        if val is None:
            missing_cols.append(col)
            continue
        if col != "ter_landform_class":
            try:
                fv = float(val)
                if math.isnan(fv):
                    missing_cols.append(col)
                    continue
                if math.isinf(fv):
                    inf_cols.append(col)
                    continue
            except (TypeError, ValueError):
                missing_cols.append(col)
                continue
        by_mod_present[mod] = by_mod_present.get(mod, 0) + 1

    missing_modalities: list[str] = []
    mod_coverage: dict[str, float] = {}
    for mod, tot in sorted(by_mod_total.items()):
        pres = by_mod_present.get(mod, 0)
        mod_coverage[mod] = round(pres / max(1, tot), 4)
        if pres == 0:
            missing_modalities.append(mod)

    # Also check sequence modality presence when model consumes sequences
    if uses_sequences and sequence_record is not None:
        for s_name, mod_lbl in (("s1", "sentinel1"), ("s2", "sentinel2"), ("ls", "landsat")):
            if not int(sequence_record.get(f"{s_name}_availability_mask", 0)) and mod_lbl not in missing_modalities:
                missing_modalities.append(mod_lbl)

    miss_pct = round(len(missing_cols) / max(1, len(required_cols)) * 100.0, 2)
    req_static_missing = [m for m in missing_modalities if m in ("weather", "terrain")]
    sat_missing = [m for m in missing_modalities if m in ("sentinel1", "sentinel2", "landsat")]

    flags: list[str] = []
    if inf_cols:
        flags.append("INVALID_FEATURE_SCHEMA")
    if req_static_missing:
        flags.append("MISSING_REQUIRED_MODALITY")
    if miss_pct >= float(r["excessive_missing_pct"]):
        flags.append("EXCESSIVE_MISSINGNESS")
    elif miss_pct >= float(r["caution_missing_pct"]):
        flags.append("MODERATE_MISSINGNESS")
    if sat_missing:
        flags.append("PARTIAL_MISSING_SATELLITE_MODALITY")

    return {
        "required_feature_count": len(required_cols),
        "missing_feature_count": len(missing_cols),
        "missing_pct": miss_pct,
        "infinite_feature_count": len(inf_cols),
        "modality_coverage": mod_coverage,
        "missing_modalities": sorted(missing_modalities),
        "missing_required_static_modalities": sorted(req_static_missing),
        "flags": flags,
        "schema_valid": len(inf_cols) == 0,
    }


def assess_temporal_usability(
    sequence_record: dict[str, Any] | None,
    *,
    required_sensors: tuple[str, ...] = ("s1", "s2", "ls"),
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate per-sensor sequence length, recency, truncation & Landsat thermal QA."""
    if not required_sensors or sequence_record is None:
        return {
            "sequence_model": False,
            "sensors": {},
            "flags": [],
        }
    r = rules or DEFAULT_POLICY_RULES
    min_obs = r["min_seq_obs_caution"]
    max_age = r["max_days_before_ref_caution"]
    flags: set[str] = set()
    sensor_report: dict[str, dict[str, Any]] = {}

    for s in required_sensors:
        cap = SENSOR_CAPS[s]
        seq = safe_json_list(sequence_record.get(f"{s}_temporal_seq_json"))
        offs = [float(x) for x in safe_json_list(sequence_record.get(f"{s}_time_offset_days_json")) if x is not None]
        raw_len = len(seq)
        truncated = raw_len > cap
        usable_len = min(raw_len, cap)
        newest_age = min(offs) if offs else None
        has_future = any(d < 0 for d in offs)
        ls_valid_lst = None
        if s == "ls":
            ls_valid_lst = sum(
                1 for item in seq if isinstance(item, dict) and item.get("lst_c") is not None and float(item["lst_c"]) >= LS_LST_PHYSICAL_MIN_C
            )
            if raw_len > 0 and ls_valid_lst == 0:
                flags.add("LANDSAT_THERMAL_UNUSABLE")

        if has_future:
            flags.add("FUTURE_OBSERVATION_DETECTED")
        if raw_len == 0:
            flags.add("PARTIAL_MISSING_SATELLITE_MODALITY")
        elif usable_len < int(min_obs[s]):
            flags.add("SPARSE_TEMPORAL_SEQUENCE")
        if newest_age is not None and newest_age > float(max_age[s]):
            flags.add("STALE_SATELLITE_OBSERVATION")

        sensor_report[s] = {
            "raw_obs_count": raw_len,
            "post_cap_obs_count": usable_len,
            "cap": cap,
            "truncated_to_most_recent_cap": truncated,
            "newest_obs_age_days": newest_age,
            "oldest_obs_age_days": max(offs) if offs else None,
            "future_obs_detected": has_future,
            "ls_valid_thermal_obs_count": ls_valid_lst,
        }

    return {
        "sequence_model": True,
        "sensors": sensor_report,
        "flags": sorted(flags),
    }


def assess_spatial_compatibility(
    geometry_metrics: dict[str, Any] | None = None,
    *,
    sampling_mode: str = "centroid",
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assess non-coordinate field geometry metrics (never accepts or stores raw GPS)."""
    if geometry_metrics is None:
        return {
            "tier": SpatialCompatibilityTier.NOT_EVALUATED_POINT_FIXTURE.value,
            "flags": [],
            "notes": ["Point fixture evaluated without agricultural field polygon geometry."],
        }
    r = rules or DEFAULT_POLICY_RULES
    area_ha = float(geometry_metrics.get("area_ha_utm", 0.0))
    holes = int(geometry_metrics.get("interior_hole_count", 0))
    c_clr = float(geometry_metrics.get("centroid_signed_dist_to_boundary_m", 0.0))
    mi_clr = float(geometry_metrics.get("max_interior_point_clearance_m", 0.0))
    eff_clr = c_clr if sampling_mode == "centroid" else mi_clr
    # Native Landsat 100 m TIRS footprint ≈ 1.0 ha (100m × 100m)
    tirs_px_equiv = round(area_ha / 1.0, 3)

    flags: list[str] = []
    notes: list[str] = []
    if eff_clr < float(r["min_spatial_clearance_m"]):
        flags.append("UNSUITABLE_SPATIAL_SUPPORT")
        notes.append(f"{sampling_mode} clearance {eff_clr:.2f} m < {r['min_spatial_clearance_m']} m boundary margin.")
    if tirs_px_equiv < float(r["min_native_tirs_pixels_acceptable"]):
        flags.append("PARTIAL_NATIVE_PIXEL_SUPPORT")
        notes.append(f"Field area {area_ha:.4f} ha spans ~{tirs_px_equiv:.2f} native 100 m TIRS pixels (< {r['min_native_tirs_pixels_acceptable']}).")
    if holes > 0 and sampling_mode == "centroid" and c_clr < 15.0:
        notes.append(f"Polygon contains {holes} interior holes; centroid sits only {c_clr:.2f} m from boundary.")

    if "UNSUITABLE_SPATIAL_SUPPORT" in flags:
        tier = SpatialCompatibilityTier.UNSUITABLE_BOUNDARY_OR_NARROW.value
    elif "PARTIAL_NATIVE_PIXEL_SUPPORT" in flags:
        tier = SpatialCompatibilityTier.PARTIAL_NATIVE_PIXEL_LIMIT.value
    else:
        tier = SpatialCompatibilityTier.COMPATIBLE_INTERIOR_ANCHORED.value

    return {
        "field_alias": geometry_metrics.get("field_alias", "unknown"),
        "sampling_mode": sampling_mode,
        "area_ha_utm": area_ha,
        "interior_hole_count": holes,
        "effective_clearance_m": round(eff_clr, 3),
        "native_tirs_100m_px_equiv": tirs_px_equiv,
        "tier": tier,
        "flags": flags,
        "notes": notes,
    }
