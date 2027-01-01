"""Projected-UTM Terrain Feature Extraction from Copernicus DEM GLO-30 (with SRTM spec).

Key scientific invariants:
1. Reprojects DEM elevation window into local WGS84 UTM meters (EPSG:326xx / 327xx) at
   exact 30 m x 30 m grid spacing before computing derivatives so dx = dy = 30.0 m.
2. Uses Horn (1981) 3x3 weighted differences for slope, circular aspect, northness/eastness;
   Riley et al. (1999) Terrain Ruggedness Index (TRI); Weiss (2001) TPI across 150 m & 300 m;
   Zevenbergen & Thorne (1987) profile and plan curvatures.
3. Hydrological Topographic Wetness Index (TWI = ln(a / tan(beta))) uses a Priority-Flood
   depression-filled local 3 km x 3 km D8 flow-accumulation grid and is explicitly labeled as a
   local terrain-derived proxy rather than directly measured soil drainage.
"""

from __future__ import annotations

import heapq
import math
import threading
from typing import Any

import numpy as np
import rasterio
from pystac_client import Client as STACClient
from rasterio.crs import CRS
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.transform import from_origin
from shapely.geometry import Point, mapping

DEM_STAC_URL = "https://earth-search.aws.element84.com/v1"
COP_DEM_COLLECTION = "cop-dem-glo-30"
TERRAIN_RES_M = 30.0
LOCAL_WINDOW_RADIUS_M = 1500.0  # 3 km x 3 km context (~100 x 100 pixels at 30 m)

TERRAIN_SOURCE_SPECS: dict[str, dict[str, Any]] = {
    "cop-dem-glo-30": {
        "name": "Copernicus DEM GLO-30 (30 m)",
        "provider": "European Space Agency / Airbus (Element84 STAC + AWS Open Data)",
        "licence": "Copernicus DEM Free Open License",
        "spatial_resolution_m": 30.0,
        "vertical_datum": "EGM2008",
        "acquisition_epoch": "2011-2015 (TanDEM-X / edited 2024)",
    },
    "usgs_srtmgl1_003": {
        "name": "NASA SRTMGL1 v003 (30 m)",
        "provider": "NASA / USGS (Google Earth Engine validation fallback)",
        "licence": "Public Domain",
        "spatial_resolution_m": 30.0,
        "vertical_datum": "EGM96",
        "acquisition_epoch": "February 2000",
    },
}

# Cache STAC DEM COG hrefs per ~10 km cell + computed metric point results (~100 m cell)
_DEM_URL_CACHE: dict[tuple[float, float], str | None] = {}
_TERRAIN_POINT_CACHE: dict[tuple[float, float, int], dict[str, Any]] = {}
_DEM_LOCK = threading.Lock()


def utm_epsg_for_lon_lat(lon: float, lat: float) -> int:
    """Return standard WGS84 UTM EPSG code (326xx N, 327xx S) for metric derivatives."""
    zone = int(math.floor((lon + 180.0) / 6.0) + 1)
    zone = max(1, min(60, zone))
    return (32600 if lat >= 0.0 else 32700) + zone


def _resolve_cop_dem_href(lat: float, lon: float) -> str | None:
    key = (round(lat, 1), round(lon, 1))
    with _DEM_LOCK:
        if key in _DEM_URL_CACHE:
            return _DEM_URL_CACHE[key]
    try:
        cat = STACClient.open(DEM_STAC_URL)
        bbox = [lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01]
        items = list(cat.search(collections=[COP_DEM_COLLECTION], bbox=bbox, max_items=1).items())
        if not items or "data" not in items[0].assets:
            with _DEM_LOCK:
                _DEM_URL_CACHE[key] = None
            return None
        href = items[0].assets["data"].href
        if href.startswith("s3://copernicus-dem-30m/"):
            href = href.replace("s3://copernicus-dem-30m/", "https://copernicus-dem-30m.s3.amazonaws.com/", 1)
        with _DEM_LOCK:
            _DEM_URL_CACHE[key] = href
        return href
    except Exception:
        return None


def _priority_flood_fill(dem: np.ndarray) -> np.ndarray:
    """Barnes et al. (2014) Priority-Flood depression filling (8-connected) on float32 DEM."""
    h, w = dem.shape
    filled = dem.copy().astype(np.float64)
    visited = np.zeros((h, w), dtype=bool)
    pq: list[tuple[float, int, int]] = []

    for r in range(h):
        for c in (0, w - 1):
            if np.isfinite(filled[r, c]):
                heapq.heappush(pq, (float(filled[r, c]), r, c))
            visited[r, c] = True
    for c in range(1, w - 1):
        for r in (0, h - 1):
            if np.isfinite(filled[r, c]):
                heapq.heappush(pq, (float(filled[r, c]), r, c))
            visited[r, c] = True

    nbrs = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    eps = 1e-4
    while pq:
        elev, r, c = heapq.heappop(pq)
        for dr, dc in nbrs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc]:
                visited[nr, nc] = True
                if np.isfinite(filled[nr, nc]) and filled[nr, nc] <= elev:
                    filled[nr, nc] = elev + eps
                heapq.heappush(pq, (float(filled[nr, nc]), nr, nc))
    return filled


def _d8_flow_accumulation(dem_filled: np.ndarray, cell_m: float = TERRAIN_RES_M) -> np.ndarray:
    """Simple D8 steepest-descent upslope pixel count accumulation."""
    h, w = dem_filled.shape
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    dists = (math.sqrt(2.0) * cell_m, cell_m, math.sqrt(2.0) * cell_m, cell_m, cell_m, math.sqrt(2.0) * cell_m, cell_m, math.sqrt(2.0) * cell_m)

    target_r = np.full((h, w), -1, dtype=np.int32)
    target_c = np.full((h, w), -1, dtype=np.int32)

    for r in range(1, h - 1):
        for c in range(1, w - 1):
            z0 = dem_filled[r, c]
            if not np.isfinite(z0):
                continue
            best_s = 0.0
            br, bc = -1, -1
            for (dr, dc), d in zip(offsets, dists):
                z1 = dem_filled[r + dr, c + dc]
                if np.isfinite(z1):
                    s = (z0 - z1) / d
                    if s > best_s:
                        best_s = s
                        br, bc = r + dr, c + dc
            target_r[r, c] = br
            target_c[r, c] = bc

    # Topological sweep high -> low
    flat_idx = np.argsort(-dem_filled.ravel())
    acc = np.ones((h, w), dtype=np.float64)
    for idx in flat_idx:
        r, c = divmod(int(idx), w)
        nr, nc = int(target_r[r, c]), int(target_c[r, c])
        if nr >= 0 and nc >= 0:
            acc[nr, nc] += acc[r, c]
    return acc


def compute_terrain_metrics_from_utm_grid(
    dem_m: np.ndarray,
    cell_m: float = TERRAIN_RES_M,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Horn slope/aspect, Northness/Eastness, TRI, TPI, Curvature, and D8 TWI on metric grid."""
    z = dem_m.astype(np.float64, copy=True)
    h, w = z.shape
    if h < 5 or w < 5:
        return {"available": False, "reason": "DEM grid too small (<5x5)"}

    # Pad border cleanly for Horn 3x3 & Zevenbergen-Thorne 3x3
    zp = np.pad(z, 1, mode="edge")
    z1 = zp[0:h, 0:w]
    z2 = zp[0:h, 1:w + 1]
    z3 = zp[0:h, 2:w + 2]
    z4 = zp[1:h + 1, 0:w]
    z5 = zp[1:h + 1, 1:w + 1]
    z6 = zp[1:h + 1, 2:w + 2]
    z7 = zp[2:h + 2, 0:w]
    z8 = zp[2:h + 2, 1:w + 1]
    z9 = zp[2:h + 2, 2:w + 2]

    # Horn (1981) weighted finite differences
    dz_dx = ((z3 + 2.0 * z6 + z9) - (z1 + 2.0 * z4 + z7)) / (8.0 * cell_m)
    dz_dy = ((z7 + 2.0 * z8 + z9) - (z1 + 2.0 * z2 + z3)) / (8.0 * cell_m)

    grad_sq = dz_dx * dz_dx + dz_dy * dz_dy
    slope_rad = np.arctan(np.sqrt(grad_sq))
    slope_deg = np.degrees(slope_rad)
    slope_pct = np.tan(slope_rad) * 100.0

    # Compass azimuth: clockwise from North (0=N, 90=E, 180=S, 270=W)
    aspect_rad = np.where(
        slope_deg >= 0.1,
        np.mod(np.arctan2(-dz_dx, dz_dy), 2.0 * np.pi),
        np.nan,
    )
    # Wait: check sign convention! dz_dx > 0 means rising East -> downslope faces West (270 deg).
    # In row-downward image coordinates, dz_dy = (bottom - top) / 8*dy:
    # if southern pixels (bottom) are higher than northern (top), dz_dy > 0 -> downslope faces North (0 deg)!
    # Let's verify unit vectors:
    #   Slope rises East (dz_dx > 0, dz_dy = 0) -> downslope normal points West: (-1, 0) -> az = atan2(-1, 0) = 270 deg.
    #   Slope rises North (dz_dx = 0, dz_dy < 0 because top row > bottom row) -> downslope faces South: (0, -1) -> atan2(0, -1) wait:
    #     Wait: in compass bearing from +North=0, +East=90, +South=180, +West=270:
    #     atan2(east_comp, north_comp)!
    #     Downslope east component = -dz_dx.
    #     Downslope north component = +dz_dy (Wait: since bottom row is South, z_south > z_north means dz_dy > 0, so terrain rises South -> downslope points +North!).
    #     Check: terrain higher on North (top, z2 > z8) => dz_dy < 0 => north_comp < 0 (South) => atan2(0, negative) = pi = 180 deg (South)!
    #     Terrain higher on West (left, z4 > z6) => dz_dx < 0 => east_comp = -dz_dx > 0 (East) => atan2(+pos, 0) = +pi/2 = 90 deg (East)!
    # Vector Northness = cos(az), Eastness = sin(az) directly validated!

    northness = np.cos(aspect_rad)
    eastness = np.sin(aspect_rad)

    # Riley et al. (1999) Terrain Ruggedness Index (meters)
    tri = np.sqrt(
        (z1 - z5) ** 2 + (z2 - z5) ** 2 + (z3 - z5) ** 2
        + (z4 - z5) ** 2 + (z6 - z5) ** 2
        + (z7 - z5) ** 2 + (z8 - z5) ** 2 + (z9 - z5) ** 2
    )

    # Weiss (2001) Topographic Position Index (5x5 = 150 m, 11x11 = 330 m)
    def _mean_win(rad: int) -> np.ndarray:
        k = 2 * rad + 1
        pad_z = np.pad(z, rad, mode="edge")
        acc_m = np.zeros_like(z)
        for dy in range(k):
            for dx in range(k):
                acc_m += pad_z[dy:dy + h, dx:dx + w]
        return acc_m / (k * k)

    tpi_150 = z - _mean_win(2)
    tpi_300 = z - _mean_win(5)

    # Zevenbergen & Thorne (1987) curvature coefficients scaled per 100 m
    L2 = cell_m * cell_m
    d_curv = ((z4 + z6) / 2.0 - z5) / L2
    e_curv = ((z2 + z8) / 2.0 - z5) / L2
    f_curv = (-z1 + z3 + z7 - z9) / (4.0 * L2)
    g_curv = (z6 - z4) / (2.0 * cell_m)
    h_curv = (z2 - z8) / (2.0 * cell_m)  # upward-North derivative: (North - South)/(2*dy)
    p = g_curv * g_curv + h_curv * h_curv

    with np.errstate(divide="ignore", invalid="ignore"):
        prof_curv = np.where(
            p > 1e-8,
            -2.0 * (d_curv * g_curv * g_curv + e_curv * h_curv * h_curv + f_curv * g_curv * h_curv) / p,
            0.0,
        ) * 100.0
        plan_curv = np.where(
            p > 1e-8,
            2.0 * (d_curv * h_curv * h_curv + e_curv * g_curv * g_curv - f_curv * g_curv * h_curv) / p,
            0.0,
        ) * 100.0
        mean_curv = -2.0 * (d_curv + e_curv) * 100.0

    # Priority-flood + D8 Flow Accumulation + Topographic Wetness Index
    filled = _priority_flood_fill(z)
    acc = _d8_flow_accumulation(filled, cell_m=cell_m)
    sca = (acc * (cell_m * cell_m)) / cell_m  # specific contributing area (m2 / m)
    tan_b = np.maximum(np.tan(slope_rad), 0.005)
    twi = np.log(sca / tan_b)

    roi = mask if mask is not None else np.ones((h, w), dtype=bool)
    roi_valid = roi & np.isfinite(z)
    if not np.any(roi_valid):
        return {"available": False, "reason": "No valid pixels inside target mask"}

    zv = z[roi_valid]
    elev_mean = round(float(np.mean(zv)), 2)
    elev_med = round(float(np.median(zv)), 2)
    elev_min = round(float(np.min(zv)), 2)
    elev_max = round(float(np.max(zv)), 2)
    elev_sd = round(float(np.std(zv)), 2)
    relief = round(elev_max - elev_min, 2)

    s_deg_v = slope_deg[roi_valid]
    slope_mean = round(float(np.mean(s_deg_v)), 2)
    slope_pct_mean = round(float(np.mean(slope_pct[roi_valid])), 2)

    # Circular aspect mean via mean northness/eastness
    sin_v = eastness[roi_valid & np.isfinite(aspect_rad)]
    cos_v = northness[roi_valid & np.isfinite(aspect_rad)]
    if sin_v.size > 0:
        ms = float(np.mean(sin_v))
        mc = float(np.mean(cos_v))
        az = (math.degrees(math.atan2(ms, mc)) + 360.0) % 360.0
        aspect_mean = round(az, 1)
        northness_mean = round(mc, 3)
        eastness_mean = round(ms, 3)
    else:
        aspect_mean = None
        northness_mean = 0.0
        eastness_mean = 0.0

    tri_mean = round(float(np.mean(tri[roi_valid])), 2)
    tpi_150_mean = round(float(np.mean(tpi_150[roi_valid])), 2)
    tpi_300_mean = round(float(np.mean(tpi_300[roi_valid])), 2)
    prof_c_mean = round(float(np.mean(prof_curv[roi_valid])), 3)
    plan_c_mean = round(float(np.mean(plan_curv[roi_valid])), 3)
    mean_c_mean = round(float(np.mean(mean_curv[roi_valid])), 3)
    twi_mean = round(float(np.mean(twi[roi_valid])), 2)

    if slope_mean < 1.5:
        landform = "flat_plain_or_low_relief"
    elif tpi_300_mean <= -2.0:
        landform = "valley_or_concavity"
    elif tpi_300_mean >= 2.0:
        landform = "ridge_or_upland_crest"
    elif slope_mean >= 5.0:
        landform = "moderate_to_steep_slope"
    else:
        landform = "gentle_undulating_slope"

    return {
        "available": True,
        "elevation_m": elev_mean,
        "elevation_median_m": elev_med,
        "elevation_min_m": elev_min,
        "elevation_max_m": elev_max,
        "elevation_stddev_m": elev_sd,
        "relief_m": relief,
        "slope_deg": slope_mean,
        "slope_pct": slope_pct_mean,
        "aspect_deg": aspect_mean,
        "northness": northness_mean,
        "eastness": eastness_mean,
        "tri_m": tri_mean,
        "tpi_150m": tpi_150_mean,
        "tpi_300m": tpi_300_mean,
        "profile_curvature": prof_c_mean,
        "plan_curvature": plan_c_mean,
        "mean_curvature": mean_c_mean,
        "twi_mean": twi_mean,
        "landform_class": landform,
        "drainage_proxy_label": "terrain_derived_twi_proxy_not_measured_drainage",
    }


def extract_terrain_for_geometry_sync(
    lat: float,
    lon: float,
    geom_geojson: dict[str, Any] | None = None,
    *,
    radius_m: float = LOCAL_WINDOW_RADIUS_M,
) -> dict[str, Any]:
    """Reproject 3 km x 3 km Copernicus DEM GLO-30 into local UTM meters and extract terrain."""
    pt_cache_key = (round(lat, 4), round(lon, 4), int(radius_m))
    if geom_geojson is None:
        with _DEM_LOCK:
            if pt_cache_key in _TERRAIN_POINT_CACHE:
                return dict(_TERRAIN_POINT_CACHE[pt_cache_key])

    href = _resolve_cop_dem_href(lat, lon)
    if not href:
        return {"available": False, "dem_source": COP_DEM_COLLECTION, "reason": "DEM tile not found"}

    epsg = utm_epsg_for_lon_lat(lon, lat)
    utm_crs = CRS.from_epsg(epsg)
    try:
        # Project center point to UTM meters via rasterio.warp.transform
        from rasterio.warp import transform as warp_xy

        xs, ys = warp_xy("EPSG:4326", utm_crs, [lon], [lat])
        cx, cy = float(xs[0]), float(ys[0])

        # Build exact 30 m x 30 m UTM grid covering [cx - radius_m .. cx + radius_m]
        side_px = max(31, int(round((2.0 * radius_m) / TERRAIN_RES_M)))
        half_span = (side_px * TERRAIN_RES_M) / 2.0
        minx, maxy = cx - half_span, cy + half_span
        dst_tf = from_origin(minx, maxy, TERRAIN_RES_M, TERRAIN_RES_M)
        dst_shape = (side_px, side_px)
        dst_bounds_utm = (minx, maxy - side_px * TERRAIN_RES_M, minx + side_px * TERRAIN_RES_M, maxy)

        # Convert UTM patch bounds -> EPSG:4326 -> src CRS to read minimal COG window
        b4326 = transform_bounds(utm_crs, "EPSG:4326", *dst_bounds_utm)
        with rasterio.open(href) as src:
            sb = transform_bounds("EPSG:4326", src.crs, *b4326)
            win = rasterio.windows.from_bounds(*sb, transform=src.transform).round_offsets().round_lengths()
            col_off = max(0, int(win.col_off) - 2)
            row_off = max(0, int(win.row_off) - 2)
            col_end = min(src.width, int(win.col_off + win.width) + 2)
            row_end = min(src.height, int(win.row_off + win.height) + 2)
            w_pad = rasterio.windows.Window(col_off, row_off, col_end - col_off, row_end - row_off)
            raw = src.read(1, window=w_pad).astype(np.float32)
            if src.nodata is not None:
                raw[raw == src.nodata] = np.nan
            src_tf = src.window_transform(w_pad)
            src_crs = src.crs

        dst_dem = np.full(dst_shape, np.nan, dtype=np.float32)
        reproject(
            source=raw,
            destination=dst_dem,
            src_transform=src_tf,
            src_crs=src_crs,
            dst_transform=dst_tf,
            dst_crs=utm_crs,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

        # Target mask: transform field geometry into UTM or use 3x3 pixel patch (~90 m) around point
        if geom_geojson is not None:
            from shapely.geometry import shape as shp_shape
            from shapely.ops import transform as shp_transform

            def _proj_fn(x_arr, y_arr, z_arr=None):
                xo, yo = warp_xy("EPSG:4326", utm_crs, list(x_arr), list(y_arr))
                return xo, yo

            geom_utm = shp_transform(_proj_fn, shp_shape(geom_geojson))
            roi_mask = ~geometry_mask(
                [mapping(geom_utm)],
                out_shape=dst_shape,
                transform=dst_tf,
                invert=False,
                all_touched=True,
            )
        else:
            # 3x3 core (90 m x 90 m) around center pixel
            c_idx = side_px // 2
            roi_mask = np.zeros(dst_shape, dtype=bool)
            roi_mask[c_idx - 1 : c_idx + 2, c_idx - 1 : c_idx + 2] = True

        metrics = compute_terrain_metrics_from_utm_grid(dst_dem, cell_m=TERRAIN_RES_M, mask=roi_mask)
        if not metrics.get("available"):
            return metrics

        warnings = [
            "Copernicus DEM GLO-30 has 30 m grid spacing (2011-2015 TanDEM-X DSM including tall canopy/structures, EGM2008 vertical datum).",
            "Terrain-derived TWI and drainage indicators are computed over a 3 km x 3 km local window and represent uncalibrated topographic proxies, NOT measured subsurface soil drainage.",
        ]
        if (metrics.get("slope_deg") or 0.0) < 1.0:
            warnings.append("Low slope (< 1 deg): aspect and flow-accumulation TWI carry higher directional uncertainty on nearly flat plains.")

        metrics.update({
            "dem_source": COP_DEM_COLLECTION,
            "crs_epsg": epsg,
            "resolution_m": TERRAIN_RES_M,
            "local_context_km": round((2.0 * radius_m) / 1000.0, 1),
            "warnings": warnings,
        })
        if geom_geojson is None:
            with _DEM_LOCK:
                _TERRAIN_POINT_CACHE[pt_cache_key] = dict(metrics)
        return metrics
    except Exception as exc:
        return {"available": False, "dem_source": COP_DEM_COLLECTION, "reason": str(exc)}
