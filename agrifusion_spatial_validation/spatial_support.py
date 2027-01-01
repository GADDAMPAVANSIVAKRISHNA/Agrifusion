"""Native spatial resolution vs processing resolution & pixel support estimator (Stage 3A)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from shapely.geometry import box

MODALITY_RESOLUTION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "modality": "Sentinel-1 GRD IW (sigma0)",
        "asset_id": "COPERNICUS/S1_GRD_FLOAT",
        "native_res_m": 10.0,
        "processing_res_m": 10.0,
        "resampling_note": "Ground-range ~10 m pixel spacing (~20x22 m effective spatial resolution)",
        "research_buffer_m": 20.0,
    },
    {
        "modality": "Sentinel-2 10 m bands (B2,B3,B4,B8)",
        "asset_id": "COPERNICUS/S2_SR_HARMONIZED",
        "native_res_m": 10.0,
        "processing_res_m": 20.0,
        "resampling_note": "10 m native reduced at 20 m canonical scale in research pipeline",
        "research_buffer_m": 20.0,
    },
    {
        "modality": "Sentinel-2 20 m bands (B5-B7,B8A,B11,B12,SCL)",
        "asset_id": "COPERNICUS/S2_SR_HARMONIZED",
        "native_res_m": 20.0,
        "processing_res_m": 20.0,
        "resampling_note": "Native 20 m resolution",
        "research_buffer_m": 20.0,
    },
    {
        "modality": "Landsat 8/9 Optical SR (B2-B7)",
        "asset_id": "LANDSAT/LC08+LC09/C02/T1_L2",
        "native_res_m": 30.0,
        "processing_res_m": 30.0,
        "resampling_note": "Native 30 m optical surface reflectance",
        "research_buffer_m": 30.0,
    },
    {
        "modality": "Landsat 8/9 Thermal TIRS (ST_B10)",
        "asset_id": "LANDSAT/LC08+LC09/C02/T1_L2",
        "native_res_m": 100.0,
        "processing_res_m": 30.0,
        "resampling_note": "Native ~100 m TIRS cubic-resampled to 30 m (NOT independent 30 m thermal!)",
        "research_buffer_m": 30.0,
    },
    {
        "modality": "ERA5-Land Daily Weather",
        "asset_id": "ECMWF/ERA5_LAND/DAILY_AGGR",
        "native_res_m": 11132.0,
        "processing_res_m": 11132.0,
        "resampling_note": "~0.1 deg (~11.1 km) coarse reanalysis grid; 25 km coastal fallback",
        "research_buffer_m": 0.0,
    },
    {
        "modality": "Copernicus DEM GLO-30",
        "asset_id": "COPERNICUS/DEM/GLO30_2024_1",
        "native_res_m": 30.0,
        "processing_res_m": 30.0,
        "resampling_note": "Native 30 m elevation; Horn 3x3 slope/TRI",
        "research_buffer_m": 45.0,
    },
    {
        "modality": "MERIT Hydro v1.0.1 (upa -> TWI)",
        "asset_id": "MERIT/Hydro/v1_0_1",
        "native_res_m": 90.0,
        "processing_res_m": 30.0,
        "resampling_note": "Native ~90 m (3 arcsec) upstream area reduced on 30 m grid over 45 m buffer",
        "research_buffer_m": 45.0,
    },
)


def estimate_pixel_grid_support(
    geom_local,
    res_m: float,
    *,
    shifts: int = 4,
) -> dict[str, Any]:
    """Estimate intersecting and fully contained native pixel footprints across phase shifts.

    Because exact satellite raster origin phase is unknown without fresh field imagery,
    samples `shifts x shifts` regular grid phase offsets and reports mean/min/max estimates.
    """
    area_m2 = float(geom_local.area)
    area_px_equiv = area_m2 / (res_m ** 2)
    minx, miny, maxx, maxy = geom_local.bounds

    # Avoid building gigantic grids for 11.1 km weather cell
    if res_m >= 500.0:
        return {
            "grid_alignment_known": False,
            "area_native_pixel_equivalents": round(area_px_equiv, 6),
            "est_intersecting_pixels_mean": 1.0,
            "est_intersecting_pixels_min": 1,
            "est_intersecting_pixels_max": 1,
            "est_fully_contained_pixels_mean": 0.0,
            "est_fully_contained_pixels_min": 0,
            "est_fully_contained_pixels_max": 0,
            "boundary_pixel_fraction_est": 1.0,
        }

    inter_counts: list[int] = []
    full_counts: list[int] = []
    offsets = np.linspace(0.0, res_m, shifts, endpoint=False)
    for ox in offsets:
        for oy in offsets:
            x0 = math.floor((minx - ox) / res_m) * res_m + ox
            y0 = math.floor((miny - oy) / res_m) * res_m + oy
            n_int = 0
            n_full = 0
            cx = x0
            while cx < maxx:
                cy = y0
                while cy < maxy:
                    px = box(cx, cy, cx + res_m, cy + res_m)
                    if geom_local.intersects(px):
                        n_int += 1
                        if geom_local.contains(px):
                            n_full += 1
                    cy += res_m
                cx += res_m
            inter_counts.append(n_int)
            full_counts.append(n_full)

    avg_int = sum(inter_counts) / len(inter_counts)
    avg_full = sum(full_counts) / len(full_counts)
    bnd_frac = (avg_int - avg_full) / avg_int if avg_int > 0 else 1.0
    return {
        "grid_alignment_known": False,
        "area_native_pixel_equivalents": round(area_px_equiv, 4),
        "est_intersecting_pixels_mean": round(avg_int, 2),
        "est_intersecting_pixels_min": int(min(inter_counts)),
        "est_intersecting_pixels_max": int(max(inter_counts)),
        "est_fully_contained_pixels_mean": round(avg_full, 2),
        "est_fully_contained_pixels_min": int(min(full_counts)),
        "est_fully_contained_pixels_max": int(max(full_counts)),
        "boundary_pixel_fraction_est": round(bnd_frac, 4),
    }


def evaluate_field_spatial_support(field_alias: str, geom_local, inscribed_radius_m: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in MODALITY_RESOLUTION_SPECS:
        res_m = float(spec["native_res_m"])
        buf_m = float(spec["research_buffer_m"])
        est = estimate_pixel_grid_support(geom_local, res_m)
        eq_px = est["area_native_pixel_equivalents"]
        if res_m >= 5000.0:
            mixed_risk = "EXTREME_COARSE_GRID"
            within_field = "NOT_SUITABLE (single regional cell shared by all points)"
        elif eq_px < 1.5 or est["est_fully_contained_pixels_mean"] < 1.0:
            mixed_risk = "HIGH_MIXED_PIXEL"
            within_field = "INSUFFICIENT_NATIVE_PIXELS"
        elif est["boundary_pixel_fraction_est"] > 0.65:
            mixed_risk = "HIGH_BOUNDARY_CONTAMINATION"
            within_field = "LIMITED (majority mixed boundary pixels)"
        elif est["boundary_pixel_fraction_est"] > 0.35:
            mixed_risk = "MODERATE"
            within_field = "PARTIAL"
        else:
            mixed_risk = "LOW_TO_MODERATE"
            within_field = "SUITABLE"

        buf_contained_possible = (inscribed_radius_m >= buf_m) if buf_m > 0 else False
        rows.append({
            "field_alias": field_alias,
            "modality": spec["modality"],
            "asset_id": spec["asset_id"],
            "native_res_m": res_m,
            "processing_res_m": spec["processing_res_m"],
            "resampling_note": spec["resampling_note"],
            "research_buffer_m": buf_m,
            "full_buffer_containment_possible": buf_contained_possible if buf_m > 0 else None,
            **est,
            "mixed_pixel_risk": mixed_risk,
            "within_field_suitability": within_field,
        })
    return rows
