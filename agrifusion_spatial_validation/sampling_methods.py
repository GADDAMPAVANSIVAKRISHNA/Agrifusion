"""Five isolated spatial sampling methods & research buffer containment analysis (Stage 3B).

Method A — Geometric centroid (rejected if outside polygon or inside a hole).
Method B — Representative interior point (Shapely representative_point + max-interior clearance).
Method C — Distributed interior sampling (k in {1,3,5,9,16,25}, deterministic farthest-point).
Method D — Whole-field polygon aggregation (formula-order nonlinearity check, zero fake imagery).
Method E — Hybrid adaptive spatial sampling (rules driven by geometry/support, NO predictions).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from shapely.geometry import Point

RESEARCH_BUFFERS_M: dict[str, float] = {
    "sentinel1": 20.0,
    "sentinel2": 20.0,
    "landsat": 30.0,
    "terrain": 45.0,
}

SAMPLE_BUDGETS: tuple[int, ...] = (1, 3, 5, 9, 16, 25)


def method_a_centroid(geom_local) -> dict[str, Any]:
    """Method A: Geometric centroid (rejected as interior point if outside or inside hole)."""
    c = geom_local.centroid
    inside = bool(geom_local.contains(c))
    signed_dist = float(c.distance(geom_local.boundary)) if inside else -float(c.distance(geom_local.boundary))
    return {
        "method": "A_geometric_centroid",
        "point": (float(c.x), float(c.y)),
        "inside_polygon": inside,
        "accepted_as_interior": inside,
        "rejection_reason": None if inside else "centroid_outside_polygon_or_inside_hole",
        "signed_dist_to_boundary_m": round(signed_dist, 3),
    }


def method_b_representative_interior(geom_local, pole_local: tuple[float, float]) -> dict[str, Any]:
    """Method B: Valid interior point + maximum-interior-distance (polylabel) candidate."""
    rep = geom_local.representative_point()
    pole = Point(pole_local[0], pole_local[1])
    b = geom_local.boundary
    rep_d = float(rep.distance(b)) if geom_local.contains(rep) else 0.0
    pole_d = float(pole.distance(b)) if geom_local.contains(pole) else 0.0
    return {
        "method": "B_representative_interior",
        "shapely_rep_point": (float(rep.x), float(rep.y)),
        "shapely_rep_dist_to_boundary_m": round(rep_d, 3),
        "max_interior_point": (float(pole.x), float(pole.y)),
        "max_interior_dist_to_boundary_m": round(pole_d, 3),
        "selected_point": (float(pole.x), float(pole.y)) if pole_d >= rep_d else (float(rep.x), float(rep.y)),
        "selected_clearance_m": round(max(rep_d, pole_d), 3),
        "inside_polygon": True,
    }


def method_c_distributed_interior(
    geom_local,
    k_target: int,
    *,
    min_spacing_m: float = 20.0,
    seed_point: tuple[float, float] | None = None,
    grid_res_n: int = 45,
) -> dict[str, Any]:
    """Method C: Deterministic farthest-point interior sampling respecting minimum spacing.

    Never forces unattainable sample counts; stops honestly when no interior candidate
    satisfies `min_spacing_m`.
    """
    minx, miny, maxx, maxy = geom_local.bounds
    boundary = geom_local.boundary
    xs = np.linspace(minx, maxx, grid_res_n)
    ys = np.linspace(miny, maxy, grid_res_n)

    candidates: list[tuple[float, float, float]] = []
    for x in xs:
        for y in ys:
            p = Point(float(x), float(y))
            if geom_local.contains(p):
                candidates.append((float(x), float(y), float(p.distance(boundary))))

    if not candidates:
        return {
            "method": f"C_distributed_k{k_target}",
            "k_requested": k_target,
            "k_achieved": 0,
            "feasible": False,
            "min_spacing_m": min_spacing_m,
            "points": [],
            "min_pairwise_dist_m": None,
            "mean_boundary_clearance_m": None,
            "min_boundary_clearance_m": None,
        }

    # Deterministic start: provided seed_point or deepest interior candidate
    if seed_point is not None and geom_local.contains(Point(*seed_point)):
        sp = Point(*seed_point)
        chosen: list[tuple[float, float, float]] = [(sp.x, sp.y, float(sp.distance(boundary)))]
    else:
        candidates_sorted = sorted(candidates, key=lambda t: (-t[2], round(t[0], 4), round(t[1], 4)))
        chosen = [candidates_sorted[0]]

    while len(chosen) < k_target:
        best = None
        best_key = (-1.0, -1.0, 0.0, 0.0)
        for cx, cy, cd in candidates:
            d_min = min(math.hypot(cx - px, cy - py) for px, py, _ in chosen)
            if d_min < min_spacing_m:
                continue
            key = (d_min, cd, -cx, -cy)
            if key > best_key:
                best_key = key
                best = (cx, cy, cd)
        if best is None:
            break
        chosen.append(best)

    pts = [(round(x, 3), round(y, 3)) for x, y, _ in chosen]
    clears = [d for _, _, d in chosen]
    pair_dists = [
        math.hypot(chosen[i][0] - chosen[j][0], chosen[i][1] - chosen[j][1])
        for i in range(len(chosen))
        for j in range(i + 1, len(chosen))
    ]
    return {
        "method": f"C_distributed_k{k_target}",
        "k_requested": k_target,
        "k_achieved": len(chosen),
        "feasible": len(chosen) == k_target,
        "min_spacing_m": min_spacing_m,
        "points": pts,
        "min_pairwise_dist_m": round(min(pair_dists), 3) if pair_dists else None,
        "mean_boundary_clearance_m": round(sum(clears) / len(clears), 3),
        "min_boundary_clearance_m": round(min(clears), 3),
    }


def method_d_aggregation_order_demo() -> dict[str, Any]:
    """Demonstrate mathematically why mean(NDVI(b)) != NDVI(mean(b)) (Jensen's inequality).

    Explicitly tagged as a deterministic mathematical illustration — NOT satellite data.
    """
    # Two synthetic pixels: bright bare soil + dense vegetation
    nir = np.array([0.18, 0.55], dtype=np.float64)
    red = np.array([0.16, 0.05], dtype=np.float64)
    ndvi_pixels = (nir - red) / (nir + red)
    agg_after = float(np.mean(ndvi_pixels))
    agg_before = float((np.mean(nir) - np.mean(red)) / (np.mean(nir) + np.mean(red)))
    return {
        "note": "synthetic_mathematical_illustration_only_not_satellite_data",
        "mean_of_pixel_ndvi_agg_after": round(agg_after, 6),
        "ndvi_of_mean_bands_agg_before": round(agg_before, 6),
        "abs_difference": round(abs(agg_after - agg_before), 6),
        "interchangeable": False,
    }


def method_e_hybrid_adaptive(geom_audit: dict[str, Any], geom_local) -> dict[str, Any]:
    """Method E: Experimental rule-based hybrid adaptive strategy (NO model predictions)."""
    area_ha = geom_audit["area_ha_utm"]
    eff_w = geom_audit["effective_width_2a_over_p_m"]
    compact = geom_audit["compactness_polsby_popper"]
    pole_r = geom_audit["max_interior_point_clearance_m"]
    cent_ok = geom_audit["centroid_inside_polygon"]
    holes = geom_audit["interior_hole_count"]

    if pole_r < 20.0:
        spacing = 15.0
        k_rec = 1 if area_ha < 0.5 else 3
        rule = "narrow_or_small_field_use_max_interior_point_with_contamination_warning"
    elif area_ha < 1.5:
        spacing = 25.0
        k_rec = 3 if eff_w >= 40.0 else 1
        rule = "small_field_1_to_3_interior_points_warn_landsat_tirs"
    elif area_ha <= 5.0:
        spacing = 40.0
        k_rec = 5 if compact >= 0.3 else 3
        rule = "medium_or_elongated_field_3_to_5_distributed_interior_points"
    else:
        spacing = 60.0
        k_rec = 9 if compact >= 0.35 else 5
        rule = "large_field_5_to_9_distributed_interior_points"

    if (not cent_ok) or holes > 0:
        rule += "_centroid_unsafe_prefer_max_interior_seed"

    samp = method_c_distributed_interior(
        geom_local,
        k_rec,
        min_spacing_m=spacing,
        seed_point=geom_audit["_pole_local"],
    )
    return {
        "method": "E_hybrid_adaptive",
        "rule_applied": rule,
        "recommended_k": samp["k_achieved"],
        "spacing_m": spacing,
        "points": samp["points"],
        "min_boundary_clearance_m": samp["min_boundary_clearance_m"],
        "mean_boundary_clearance_m": samp["mean_boundary_clearance_m"],
        "min_pairwise_dist_m": samp["min_pairwise_dist_m"],
        "uses_model_predictions": False,
        "provisional_unvalidated_without_ground_truth": True,
    }


def analyze_buffer_containment(
    geom_local,
    points: list[tuple[float, float]],
    buffer_m: float,
    *,
    field_alias: str,
    strategy_label: str,
    modality: str,
) -> dict[str, Any]:
    """Compute exact circular research buffer containment, leakage, and pairwise overlap."""
    if not points:
        return {
            "field_alias": field_alias,
            "strategy": strategy_label,
            "modality": modality,
            "buffer_m": buffer_m,
            "n_points": 0,
            "full_containment_count": 0,
            "any_fully_contained": False,
        }
    bufs = [Point(x, y).buffer(buffer_m, resolution=64) for x, y in points]
    single_area = math.pi * (buffer_m ** 2)
    in_pcts = []
    out_pcts = []
    boundary_dists = []
    full_cnt = 0
    for (x, y), b in zip(points, bufs):
        pt = Point(x, y)
        inside_pt = geom_local.contains(pt)
        b_dist = float(pt.distance(geom_local.boundary)) if inside_pt else -float(pt.distance(geom_local.boundary))
        inter = float(b.intersection(geom_local).area)
        pct_in = (inter / float(b.area)) * 100.0 if b.area > 0 else 0.0
        in_pcts.append(pct_in)
        out_pcts.append(100.0 - pct_in)
        boundary_dists.append(b_dist)
        if pct_in >= 99.9:
            full_cnt += 1

    # Union overlap redundancy metric across multiple buffers
    sum_areas = sum(float(b.area) for b in bufs)
    union_geom = bufs[0]
    for b in bufs[1:]:
        union_geom = union_geom.union(b)
    union_area = float(union_geom.area)
    overlap_redundancy_pct = ((sum_areas - union_area) / sum_areas * 100.0) if sum_areas > 0 and len(bufs) > 1 else 0.0
    union_in_field_pct = (float(union_geom.intersection(geom_local).area) / float(geom_local.area) * 100.0) if geom_local.area > 0 else 0.0

    # Pairwise max overlap
    max_pair_ov_pct = 0.0
    for i in range(len(bufs)):
        for j in range(i + 1, len(bufs)):
            ov = float(bufs[i].intersection(bufs[j]).area) / single_area * 100.0
            max_pair_ov_pct = max(max_pair_ov_pct, ov)

    return {
        "field_alias": field_alias,
        "strategy": strategy_label,
        "modality": modality,
        "buffer_m": buffer_m,
        "n_points": len(points),
        "single_buffer_area_m2": round(single_area, 2),
        "mean_inside_field_pct": round(sum(in_pcts) / len(in_pcts), 2),
        "min_inside_field_pct": round(min(in_pcts), 2),
        "mean_outside_field_pct": round(sum(out_pcts) / len(out_pcts), 2),
        "full_containment_count": full_cnt,
        "any_fully_contained": full_cnt > 0,
        "min_point_boundary_dist_m": round(min(boundary_dists), 2),
        "mean_point_boundary_dist_m": round(sum(boundary_dists) / len(boundary_dists), 2),
        "buffer_overlap_redundancy_pct": round(overlap_redundancy_pct, 2),
        "max_pairwise_overlap_pct": round(max_pair_ov_pct, 2),
        "field_area_covered_by_union_pct": round(union_in_field_pct, 2),
        "clipped_alternative_note": "Original circular research buffer reported unclipped; boundary clipping is experimental only.",
    }
