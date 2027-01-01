"""Projected-CRS agricultural field geometry audit & normalized local export (Stage 3A)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pyproj import CRS, Geod, Transformer
from shapely import make_valid
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import transform as shp_transform

GEOD = Geod(ellps="WGS84")


def utm_epsg_from_geom_wgs84(geom_wgs84) -> int:
    c = geom_wgs84.centroid
    zone = max(1, min(60, int(math.floor((c.x + 180.0) / 6.0) + 1)))
    return (32600 if c.y >= 0.0 else 32700) + zone


def project_wgs84_to_utm(geom_wgs84, utm_epsg: int | None = None):
    epsg = utm_epsg or utm_epsg_from_geom_wgs84(geom_wgs84)
    tf = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_epsg(epsg), always_xy=True)
    return shp_transform(tf.transform, geom_wgs84), epsg


def _count_duplicate_vertices(geom) -> int:
    dups = 0
    polys = [geom] if isinstance(geom, Polygon) else (list(geom.geoms) if isinstance(geom, MultiPolygon) else [])
    for poly in polys:
        for ring in [poly.exterior] + list(poly.interiors):
            coords = list(ring.coords)
            # Exclude closing vertex equal to first vertex
            core = coords[:-1] if len(coords) > 1 and coords[0] == coords[-1] else coords
            seen = set()
            for pt in core:
                key = (round(pt[0], 6), round(pt[1], 6))
                if key in seen:
                    dups += 1
                seen.add(key)
    return dups


def _count_vertices_and_holes(geom) -> tuple[int, int, int]:
    polys = [geom] if isinstance(geom, Polygon) else (list(geom.geoms) if isinstance(geom, MultiPolygon) else [])
    n_verts = 0
    n_holes = 0
    for poly in polys:
        n_verts += max(0, len(poly.exterior.coords) - 1)
        n_holes += len(poly.interiors)
        for hole in poly.interiors:
            n_verts += max(0, len(hole.coords) - 1)
    return len(polys), n_holes, n_verts


def _max_inscribed_interior_point(geom_utm, grid_n: int = 80) -> tuple[Point, float]:
    """Compute high-resolution maximum-interior-distance point (polylabel approximation).

    Searches bounding box grid + local refinement around best cell strictly inside polygon
    (excluding holes!). Works on Polygon and MultiPolygon.
    """
    minx, miny, maxx, maxy = geom_utm.bounds
    boundary = geom_utm.boundary
    best_pt = geom_utm.representative_point()
    best_d = float(best_pt.distance(boundary)) if geom_utm.contains(best_pt) else 0.0

    # Coarse grid
    xs = np.linspace(minx, maxx, grid_n)
    ys = np.linspace(miny, maxy, grid_n)
    for x in xs:
        for y in ys:
            p = Point(float(x), float(y))
            if geom_utm.contains(p):
                d = float(p.distance(boundary))
                if d > best_d:
                    best_d = d
                    best_pt = p

    # Local refinement around best_pt
    dx = (maxx - minx) / max(1, grid_n - 1)
    dy = (maxy - miny) / max(1, grid_n - 1)
    for scale in (1.0, 0.25, 0.06):
        rx = np.linspace(best_pt.x - dx * scale, best_pt.x + dx * scale, 21)
        ry = np.linspace(best_pt.y - dy * scale, best_pt.y + dy * scale, 21)
        for x in rx:
            for y in ry:
                p = Point(float(x), float(y))
                if geom_utm.contains(p):
                    d = float(p.distance(boundary))
                    if d > best_d:
                        best_d = d
                        best_pt = p

    return best_pt, best_d


def normalize_geom_to_local_meters(geom_utm) -> tuple[Any, tuple[float, float]]:
    """Shift projected UTM geometry so SW bounding-box corner sits at (0, 0) (privacy safe)."""
    minx, miny, _, _ = geom_utm.bounds
    shifted = shp_transform(lambda x, y: (x - minx, y - miny), geom_utm)
    return shifted, (float(minx), float(miny))


def audit_geometry(
    geom_wgs84_or_utm,
    *,
    alias: str,
    is_projected_input: bool = False,
    utm_epsg: int | None = None,
    postgis_area_m2: float | None = None,
    postgis_perim_m: float | None = None,
) -> dict[str, Any]:
    """Perform complete projected-CRS geometry audit on an isolated copy (never mutates DB)."""
    from shapely.validation import explain_validity

    raw_geom = geom_wgs84_or_utm
    raw_valid = bool(raw_geom.is_valid)
    raw_reason = explain_validity(raw_geom)
    has_self_int = (not raw_valid) and ("self-intersection" in raw_reason.lower() or "ring self-intersection" in raw_reason.lower())

    repaired = False
    work_raw = raw_geom
    if not raw_valid:
        work_raw = make_valid(raw_geom)
        repaired = True

    if is_projected_input:
        geom_utm = work_raw
        eff_epsg = utm_epsg or 0
        geod_area = None
        geod_perim = None
    else:
        geom_utm, eff_epsg = project_wgs84_to_utm(work_raw, utm_epsg=utm_epsg)
        geod_area_signed, geod_perim_raw = GEOD.geometry_area_perimeter(work_raw)
        geod_area = abs(float(geod_area_signed))
        geod_perim = float(geod_perim_raw)

    # Extract polygonal area if make_valid produced a GeometryCollection
    if geom_utm.geom_type == "GeometryCollection":
        polys = [g for g in geom_utm.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        if len(polys) == 1:
            geom_utm = polys[0]
        elif polys:
            flat_p = []
            for pg in polys:
                flat_p.extend(list(pg.geoms) if isinstance(pg, MultiPolygon) else [pg])
            geom_utm = MultiPolygon(flat_p)

    n_parts, n_holes, n_verts = _count_vertices_and_holes(geom_utm)
    dup_verts = _count_duplicate_vertices(geom_utm)

    area_m2 = float(geom_utm.area)
    area_ha = area_m2 / 10000.0
    perim_m = float(geom_utm.length)
    minx, miny, maxx, maxy = geom_utm.bounds
    bbox_w = maxx - minx
    bbox_h = maxy - miny

    # Minimum rotated rectangle dimensions
    mrr = geom_utm.minimum_rotated_rectangle
    if mrr.geom_type == "Polygon":
        mrr_coords = list(mrr.exterior.coords)
        e1 = math.hypot(mrr_coords[1][0] - mrr_coords[0][0], mrr_coords[1][1] - mrr_coords[0][1])
        e2 = math.hypot(mrr_coords[2][0] - mrr_coords[1][0], mrr_coords[2][1] - mrr_coords[1][1])
        max_len = max(e1, e2)
        mrr_width = min(e1, e2)
    else:
        max_len = max(bbox_w, bbox_h)
        mrr_width = min(bbox_w, bbox_h)

    aspect_ratio = (max_len / mrr_width) if mrr_width > 1e-6 else float("inf")
    compactness = (4.0 * math.pi * area_m2 / (perim_m ** 2)) if perim_m > 1e-6 else 0.0
    hull_area = float(geom_utm.convex_hull.area)
    solidity = (area_m2 / hull_area) if hull_area > 1e-6 else 0.0
    complexity_idx = n_verts / max(math.sqrt(area_m2), 1e-6)
    min_eff_width_by_area = (2.0 * area_m2 / perim_m) if perim_m > 1e-6 else 0.0  # Hydraulic diameter proxy (4A/P / 2 = 2A/P)

    cent = geom_utm.centroid
    cent_inside = bool(geom_utm.contains(cent))
    cent_dist_boundary = float(cent.distance(geom_utm.boundary)) if cent_inside else -float(cent.distance(geom_utm.boundary))

    rep_pt = geom_utm.representative_point()
    rep_inside = bool(geom_utm.contains(rep_pt))
    rep_dist_boundary = float(rep_pt.distance(geom_utm.boundary)) if rep_inside else 0.0

    pole_pt, pole_radius = _max_inscribed_interior_point(geom_utm)
    # Effective max inscribed width = 2 * max_inscribed_radius
    inscribed_diam_m = 2.0 * pole_radius

    geom_local, origin_shift = normalize_geom_to_local_meters(geom_utm)

    return {
        "field_alias": alias,
        "geom_type": str(raw_geom.geom_type),
        "input_crs": "LOCAL_METERS" if is_projected_input else "EPSG:4326",
        "projected_crs_epsg": eff_epsg,
        "is_valid_raw": raw_valid,
        "is_valid_reason_raw": raw_reason,
        "has_self_intersection": has_self_int,
        "repaired_on_isolated_copy": repaired,
        "is_multipart": n_parts > 1 or raw_geom.geom_type == "MultiPolygon",
        "part_count": n_parts,
        "interior_hole_count": n_holes,
        "vertex_count_excl_closing": n_verts,
        "duplicate_vertex_count": dup_verts,
        "area_m2_utm": round(area_m2, 3),
        "area_ha_utm": round(area_ha, 6),
        "area_ha_geodesic": round(geod_area / 10000.0, 6) if geod_area is not None else None,
        "area_ha_postgis": round(postgis_area_m2 / 10000.0, 6) if postgis_area_m2 is not None else None,
        "area_utm_vs_postgis_diff_pct": round((area_m2 - postgis_area_m2) / postgis_area_m2 * 100.0, 5) if postgis_area_m2 else None,
        "perimeter_m_utm": round(perim_m, 3),
        "perimeter_m_geodesic": round(geod_perim, 3) if geod_perim is not None else None,
        "perimeter_m_postgis": round(postgis_perim_m, 3) if postgis_perim_m is not None else None,
        "bbox_width_m": round(bbox_w, 3),
        "bbox_height_m": round(bbox_h, 3),
        "mrr_max_length_m": round(max_len, 3),
        "mrr_min_width_m": round(mrr_width, 3),
        "effective_width_2a_over_p_m": round(min_eff_width_by_area, 3),
        "max_inscribed_circle_diam_m": round(inscribed_diam_m, 3),
        "aspect_ratio_mrr": round(aspect_ratio, 3) if math.isfinite(aspect_ratio) else None,
        "compactness_polsby_popper": round(compactness, 4),
        "convex_hull_solidity": round(solidity, 4),
        "boundary_complexity_verts_per_sqrt_a": round(complexity_idx, 4),
        "centroid_inside_polygon": cent_inside,
        "centroid_signed_dist_to_boundary_m": round(cent_dist_boundary, 3),
        "rep_point_inside_polygon": rep_inside,
        "rep_point_dist_to_boundary_m": round(rep_dist_boundary, 3),
        "max_interior_point_clearance_m": round(pole_radius, 3),
        "interior_sampling_suitable_20m_buf": bool(pole_radius >= 20.0),
        "interior_sampling_suitable_30m_buf": bool(pole_radius >= 30.0),
        "interior_sampling_suitable_45m_buf": bool(pole_radius >= 45.0),
        "_geom_local": geom_local,
        "_centroid_local": (float(cent.x - origin_shift[0]), float(cent.y - origin_shift[1])),
        "_rep_local": (float(rep_pt.x - origin_shift[0]), float(rep_pt.y - origin_shift[1])),
        "_pole_local": (float(pole_pt.x - origin_shift[0]), float(pole_pt.y - origin_shift[1])),
        "_origin_shift_utm": origin_shift,
    }
