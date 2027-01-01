"""Landsat 8/9 Collection 2 L2 discovery, QA masking, LST & index processing, and COG upload."""

from __future__ import annotations

import json
import os
import tempfile
import time
import urllib.request
import uuid
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from geoalchemy2.shape import to_shape
from pystac_client import Client as STACClient
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject, transform_bounds
from rio_cogeo.cogeo import cog_translate
from rio_cogeo.profiles import cog_profiles
from shapely.geometry import mapping
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert

import structlog

from app.core.landsat_processing import (
    LANDSAT_DISPLAY_CONFIG,
    LANDSAT_OPTICAL_RES_M,
    PROVIDER_LANDSAT_SPECS,
    compute_landsat_features,
    resolve_landsat_scaling,
    scale_landsat_reflectance,
    scale_landsat_surface_temp,
)
from app.tasks.pipeline import (
    MINIO_BUCKET,
    RETRY_DELAYS,
    complete_step,
    compute_zonal_stats,
    get_db_session,
    get_minio_client,
    update_job_progress,
    write_cog,
)
from app.worker import celery_app

logger = structlog.get_logger()

PC_STAC_URL = os.environ.get(
    "PC_STAC_API_URL", "https://planetarycomputer.microsoft.com/api/stac/v1"
)
PC_LANDSAT_COLLECTION = "landsat-c2-l2"
PC_LANDSAT_SAS_URL = (
    "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"
)

_LANDSAT_SAS_CACHE: dict[str, Any] = {"token": None, "fetched_at": 0.0}

# Required STAC assets in Planetary Computer landsat-c2-l2
_SR_BAND_ASSETS = ("blue", "green", "red", "nir08", "swir16", "swir22")


def _get_landsat_sas_token() -> str:
    """Fetch anonymous Planetary Computer SAS token for landsat-c2-l2 (cached ~20 min)."""
    now = time.time()
    if _LANDSAT_SAS_CACHE["token"] and (now - _LANDSAT_SAS_CACHE["fetched_at"]) < 1200:
        return str(_LANDSAT_SAS_CACHE["token"])

    req = urllib.request.Request(
        PC_LANDSAT_SAS_URL, headers={"User-Agent": "OpenFarm-Landsat/1.0"}
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    tok = data["token"]
    _LANDSAT_SAS_CACHE["token"] = tok
    _LANDSAT_SAS_CACHE["fetched_at"] = now
    return tok


def _sign_pc_href(href: str, token: str | None = None) -> str:
    tok = token or _get_landsat_sas_token()
    if "sig=" in href:
        return href
    sep = "&" if "?" in href else "?"
    return f"{href}{sep}{tok}"


def _extract_band_meta(item) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for ak in (*_SR_BAND_ASSETS, "lwir11", "qa", "emis", "qa_pixel", "qa_radsat"):
        asset = item.assets.get(ak)
        if not asset:
            continue
        rb = (asset.extra_fields or {}).get("raster:bands")
        if isinstance(rb, list) and rb and isinstance(rb[0], dict):
            meta[ak] = {
                "scale": rb[0].get("scale"),
                "offset": rb[0].get("offset"),
                "nodata": rb[0].get("nodata"),
                "data_type": rb[0].get("data_type"),
                "spatial_resolution": rb[0].get("spatial_resolution"),
            }
        else:
            meta[ak] = {}
    return meta


def discover_landsat_scenes(
    field_geom_geojson: dict,
    date_from: date,
    date_to: date,
    max_cloud_cover: float = 80.0,
    platforms: list[str] | None = None,
    max_items: int = 120,
) -> list[dict[str, Any]]:
    """Search Planetary Computer `landsat-c2-l2` for L8/L9 T1/T2 scenes and deduplicate WRS row overlaps."""
    catalog = STACClient.open(PC_STAC_URL)
    target_platforms = platforms or ["landsat-8", "landsat-9"]
    items = list(
        catalog.search(
            collections=[PC_LANDSAT_COLLECTION],
            intersects=field_geom_geojson,
            datetime=f"{date_from.isoformat()}T00:00:00Z/{date_to.isoformat()}T23:59:59Z",
            query={
                "platform": {"in": target_platforms},
                "eo:cloud_cover": {"lte": max_cloud_cover},
            },
            max_items=max_items,
        ).items()
    )
    logger.info(
        "landsat_stac_search_results",
        count=len(items),
        date_from=str(date_from),
        date_to=str(date_to),
        max_cloud_cover=max_cloud_cover,
    )
    if not items:
        return []

    # Deduplicate overlapping WRS rows on the same (date, platform): keep T1 over T2, then lower cloud cover
    grouped: dict[tuple[date, str], dict[str, Any]] = {}
    for item in items:
        props = item.properties or {}
        if not all(k in item.assets for k in (*_SR_BAND_ASSETS, "lwir11", "qa_pixel")):
            continue
        dt_obj = item.datetime
        acq_date = dt_obj.date() if dt_obj else date_from
        plat = str(props.get("platform") or "landsat").lower()
        tier = str(props.get("landsat:collection_category") or "T1").upper()
        cc = float(props.get("eo:cloud_cover") or 100.0)
        wrs_path = props.get("landsat:wrs_path")
        wrs_row = props.get("landsat:wrs_row")
        sun_elev = props.get("view:sun_elevation")

        entry = {
            "scene_id": item.id,
            "date": acq_date,
            "datetime": dt_obj.isoformat() if dt_obj else None,
            "platform": plat,
            "wrs_path": int(wrs_path) if wrs_path is not None else None,
            "wrs_row": int(wrs_row) if wrs_row is not None else None,
            "collection_tier": tier,
            "cloud_cover_pct": round(cc, 2),
            "sun_elevation_deg": round(float(sun_elev), 2) if sun_elev is not None else None,
            "assets": {
                k: item.assets[k].href
                for k in (*_SR_BAND_ASSETS, "lwir11", "qa_pixel", "qa_radsat", "qa", "emis")
                if k in item.assets
            },
            "band_meta": _extract_band_meta(item),
        }
        key = (acq_date, plat)
        prev = grouped.get(key)
        # Rank T1 ahead of T2, then lower scene cloud cover
        tier_rank = 0 if tier == "T1" else 1
        prev_rank = (0 if prev["collection_tier"] == "T1" else 1, prev["cloud_cover_pct"]) if prev else (99, 999.0)
        if prev is None or (tier_rank, cc) < prev_rank:
            grouped[key] = entry

    return sorted(grouped.values(), key=lambda x: (x["date"], x["platform"]))


def _compute_30m_grid(bounds: tuple[float, float, float, float]) -> tuple[tuple[int, int], Affine]:
    """Compute EPSG:4326 grid (~30 m pixels, minimum 6x6 for tiny fields) matching Landsat scale."""
    minx, miny, maxx, maxy = bounds
    deg_per_px = LANDSAT_OPTICAL_RES_M / 111320.0
    width = max(int(np.ceil((maxx - minx) / deg_per_px)) + 2, 6)
    height = max(int(np.ceil((maxy - miny) / deg_per_px)) + 2, 6)
    # Keep actual bounds centered with exact deg_per_px spacing
    x0 = minx - deg_per_px
    y1 = maxy + deg_per_px
    transform = Affine.translation(x0, y1) * Affine.scale(deg_per_px, -deg_per_px)
    return (height, width), transform


def _read_windowed_grid(
    signed_href: str,
    target_bounds: tuple[float, float, float, float],
    target_shape: tuple[int, int],
    target_transform: Affine,
    *,
    continuous: bool = False,
    nodata_fallback: float | None = 0.0,
    sr_scale: float | None = None,
    sr_offset: float | None = None,
    band_kind: str | None = None,
    resampling: Resampling = Resampling.nearest,
) -> np.ndarray:
    """Crop remote Landsat COG to field bounds, scale before warping if continuous, and align."""
    with rasterio.open(signed_href) as src:
        nodata = float(src.nodata) if src.nodata is not None else nodata_fallback
        src_bounds = transform_bounds("EPSG:4326", src.crs, *target_bounds)
        win = rasterio.windows.from_bounds(*src_bounds, transform=src.transform).round_offsets().round_lengths()
        col_off = max(int(win.col_off) - 2, 0)
        row_off = max(int(win.row_off) - 2, 0)
        col_end = min(int(win.col_off + win.width) + 2, src.width)
        row_end = min(int(win.row_off + win.height) + 2, src.height)

        fill_v = nodata if nodata is not None else 0
        if col_end <= col_off or row_end <= row_off:
            return np.full(target_shape, np.nan if continuous else fill_v, dtype=np.float32 if continuous else np.int64)

        w_pad = rasterio.windows.Window(col_off, row_off, col_end - col_off, row_end - row_off)
        raw = src.read(1, window=w_pad)
        src_tf = src.window_transform(w_pad)

        if continuous and band_kind in ("sr", "st"):
            sc, off, already_scaled = resolve_landsat_scaling(
                band_kind,
                stac_scale=sr_scale,
                stac_offset=sr_offset,
                src_scales=src.scales,
                src_offsets=src.offsets,
                arr_sample=raw,
            )
            if band_kind == "sr":
                scaled_src = scale_landsat_reflectance(raw, scale=sc, offset=off, nodata=nodata, already_scaled=already_scaled)
            else:
                scaled_src, _ = scale_landsat_surface_temp(raw, scale=sc, offset=off, nodata=nodata, already_scaled_kelvin=already_scaled)
            dst = np.full(target_shape, np.nan, dtype=np.float32)
            reproject(
                source=scaled_src,
                destination=dst,
                src_transform=src_tf,
                src_crs=src.crs,
                dst_transform=target_transform,
                dst_crs="EPSG:4326",
                src_nodata=np.nan,
                dst_nodata=np.nan,
                resampling=resampling,
            )
            return dst

        # Discrete QA bitmasks or unscaled integer bands (ST_QA / EMIS): ALWAYS nearest-neighbor
        src_arr = raw.astype(np.float32 if continuous else np.int64)
        dst_dtype = np.float32 if continuous else np.int64
        dst_fill = np.nan if continuous else (int(nodata) if nodata is not None else 0)
        dst = np.full(target_shape, dst_fill, dtype=dst_dtype)
        reproject(
            source=src_arr,
            destination=dst,
            src_transform=src_tf,
            src_crs=src.crs,
            dst_transform=target_transform,
            dst_crs="EPSG:4326",
            src_nodata=nodata,
            dst_nodata=dst_fill,
            resampling=Resampling.nearest,
        )
        return dst


def _write_rgb_cog(
    rgb_uint8: np.ndarray,
    transform: Affine,
    crs: str,
    org_id: str,
    field_id: str,
    scene_date: date,
    platform: str,
) -> str:
    """Write a 3-band uint8 True-Color Landsat GeoTIFF COG (B4/B3/B2) to Silo."""
    object_key = f"cogs/{org_id}/{field_id}/{scene_date.isoformat()}/{platform}_landsat_rgb.tif"
    tmp_src = tempfile.mktemp(suffix="_lrgb_src.tif")
    tmp_dst = tempfile.mktemp(suffix="_lrgb_cog.tif")
    try:
        profile = {
            "driver": "GTiff",
            "dtype": "uint8",
            "width": rgb_uint8.shape[2],
            "height": rgb_uint8.shape[1],
            "count": 3,
            "crs": crs,
            "transform": transform,
            "nodata": 0,
        }
        with rasterio.open(tmp_src, "w", **profile) as dst:
            dst.write(rgb_uint8)
        output_profile = cog_profiles.get("deflate")
        cog_translate(tmp_src, tmp_dst, output_profile, overview_level=2, quiet=True)
        get_minio_client().fput_object(
            MINIO_BUCKET, object_key, tmp_dst, content_type="image/tiff"
        )
        return f"s3://{MINIO_BUCKET}/{object_key}"
    finally:
        for p in (tmp_src, tmp_dst):
            try:
                os.unlink(p)
            except OSError:
                pass


def _recompute_landsat_deltas(session, field_id: uuid.UUID) -> None:
    """Compute delta_ndvi, delta_ndmi, delta_lst_c across consecutive valid scenes."""
    from app.models.tables import LandsatObservation

    rows = (
        session.execute(
            select(LandsatObservation)
            .where(LandsatObservation.field_id == field_id)
            .order_by(LandsatObservation.acquisition_date.asc(), LandsatObservation.platform.asc())
        )
        .scalars()
        .all()
    )
    prev_valid: LandsatObservation | None = None
    for row in rows:
        has_enough_clear = (row.valid_pixel_pct or 0.0) >= 20.0
        if prev_valid is None or not has_enough_clear:
            row.delta_ndvi = None
            row.delta_ndmi = None
            row.delta_lst_c = None
        else:
            row.delta_ndvi = (
                round(row.ndvi_mean - prev_valid.ndvi_mean, 4)
                if row.ndvi_mean is not None and prev_valid.ndvi_mean is not None
                else None
            )
            row.delta_ndmi = (
                round(row.ndmi_mean - prev_valid.ndmi_mean, 4)
                if row.ndmi_mean is not None and prev_valid.ndmi_mean is not None
                else None
            )
            row.delta_lst_c = (
                round(row.lst_c_mean - prev_valid.lst_c_mean, 3)
                if row.lst_c_mean is not None and prev_valid.lst_c_mean is not None
                else None
            )
        if has_enough_clear and row.ndvi_mean is not None:
            prev_valid = row


def process_landsat_for_field_sync(
    session,
    field,
    date_from: date,
    date_to: date,
    max_cloud_cover: float = 80.0,
    job=None,
) -> dict[str, Any]:
    """Synchronously fetch, QA-mask, compute, store COGs, and upsert Landsat observations."""
    from app.models.tables import FieldStat, LandsatObservation, RasterLayer

    geom_shape = to_shape(field.geom)
    geom_geojson = mapping(geom_shape)
    bounds = geom_shape.bounds

    if job is not None:
        update_job_progress(session, job, "scene_search")

    scenes = discover_landsat_scenes(
        geom_geojson, date_from, date_to, max_cloud_cover=max_cloud_cover
    )
    if job is not None:
        complete_step(session, job, "scene_search", {"scene_count": len(scenes)})

    if not scenes:
        return {"scenes_found": 0, "scenes_processed": 0}

    target_shape, target_transform = _compute_30m_grid(bounds)
    field_mask = ~geometry_mask(
        [geom_geojson],
        out_shape=target_shape,
        transform=target_transform,
        invert=False,
        all_touched=True,
    )

    sas_token = _get_landsat_sas_token()
    spec = PROVIDER_LANDSAT_SPECS["planetary_computer_landsat_c2_l2"]
    preproc_summary = (
        f"upstream: {','.join(spec['applied_upstream'])} | "
        f"downstream: {','.join(spec['applied_downstream'])} | "
        "30m optical / 100m native thermal on 30m grid"
    )

    processed = 0
    for idx_s, sc in enumerate(scenes):
        if job is not None:
            update_job_progress(
                session,
                job,
                "download_bands",
                {"scene": idx_s + 1, "total_scenes": len(scenes), "scene_id": sc["scene_id"]},
            )

        assets = sc["assets"]
        bmeta = sc["band_meta"]

        # Read scaled optical reflectances & surface temp onto aligned 30 m grid
        sr_arrays: dict[str, np.ndarray] = {}
        for bk in _SR_BAND_ASSETS:
            m = bmeta.get(bk, {})
            sr_arrays[bk] = _read_windowed_grid(
                _sign_pc_href(assets[bk], sas_token),
                bounds,
                target_shape,
                target_transform,
                continuous=True,
                nodata_fallback=m.get("nodata", 0.0),
                sr_scale=m.get("scale"),
                sr_offset=m.get("offset"),
                band_kind="sr",
                resampling=Resampling.bilinear,
            )

        st_m = bmeta.get("lwir11", {})
        st_kelvin = _read_windowed_grid(
            _sign_pc_href(assets["lwir11"], sas_token),
            bounds,
            target_shape,
            target_transform,
            continuous=True,
            nodata_fallback=st_m.get("nodata", 0.0),
            sr_scale=st_m.get("scale"),
            sr_offset=st_m.get("offset"),
            band_kind="st",
            resampling=Resampling.bilinear,
        )
        # Recover raw scaled Kelvin (wait: _read_windowed_grid(band_kind='st') returns Celsius; add 273.15 so compute_landsat_features detects Kelvin float without double-scaling!)
        st_kelvin_in = (st_kelvin + np.float32(273.15)).astype(np.float32)

        qa_pixel = _read_windowed_grid(
            _sign_pc_href(assets["qa_pixel"], sas_token),
            bounds,
            target_shape,
            target_transform,
            continuous=False,
            nodata_fallback=1,
            resampling=Resampling.nearest,
        )
        qa_radsat = (
            _read_windowed_grid(
                _sign_pc_href(assets["qa_radsat"], sas_token),
                bounds,
                target_shape,
                target_transform,
                continuous=False,
                nodata_fallback=0,
                resampling=Resampling.nearest,
            )
            if "qa_radsat" in assets
            else None
        )
        st_qa_raw = (
            _read_windowed_grid(
                _sign_pc_href(assets["qa"], sas_token),
                bounds,
                target_shape,
                target_transform,
                continuous=True,
                nodata_fallback=-9999.0,
                resampling=Resampling.nearest,
            )
            if "qa" in assets
            else None
        )
        emis_raw = (
            _read_windowed_grid(
                _sign_pc_href(assets["emis"], sas_token),
                bounds,
                target_shape,
                target_transform,
                continuous=True,
                nodata_fallback=-9999.0,
                resampling=Resampling.nearest,
            )
            if "emis" in assets
            else None
        )

        if job is not None:
            complete_step(session, job, "download_bands")
            update_job_progress(session, job, "compute_landsat")

        feat = compute_landsat_features(
            blue_raw=sr_arrays["blue"],
            green_raw=sr_arrays["green"],
            red_raw=sr_arrays["red"],
            nir_raw=sr_arrays["nir08"],
            swir1_raw=sr_arrays["swir16"],
            swir2_raw=sr_arrays["swir22"],
            st_raw=st_kelvin_in,
            qa_pixel=qa_pixel,
            qa_radsat=qa_radsat,
            st_qa_raw=st_qa_raw,
            emis_raw=emis_raw,
            field_mask=field_mask,
            band_meta=bmeta,
            provider="planetary_computer_landsat_c2_l2",
            grid_res_m=LANDSAT_OPTICAL_RES_M,
            field_area_ha=float(field.area_ha) if field.area_ha is not None else None,
        )
        if job is not None:
            complete_step(session, job, "compute_landsat")
            update_job_progress(session, job, "write_cog")

        org_str = str(field.org_id)
        fld_str = str(field.id)
        acq_date = sc["date"]
        plat = sc["platform"]
        sat_label = plat.replace("landsat-", "L") if plat else "Landsat"

        rgb_uri = _write_rgb_cog(
            feat.rgb_uint8_array, target_transform, "EPSG:4326", org_str, fld_str, acq_date, plat
        )
        ndvi_uri = write_cog(
            feat.ndvi_array, target_transform, "EPSG:4326", org_str, fld_str, acq_date, f"{plat}_landsat_ndvi"
        )
        ndmi_uri = write_cog(
            feat.ndmi_array, target_transform, "EPSG:4326", org_str, fld_str, acq_date, f"{plat}_landsat_ndmi"
        )
        lst_uri = write_cog(
            feat.lst_c_array, target_transform, "EPSG:4326", org_str, fld_str, acq_date, f"{plat}_landsat_lst"
        )

        # Register NDVI/NDMI/LST/RGB in RasterLayer & FieldStat cleanly under Landsat layer types
        layer_map = [
            ("LANDSAT_NDVI", feat.ndvi_array, ndvi_uri),
            ("LANDSAT_NDMI", feat.ndmi_array, ndmi_uri),
            ("LANDSAT_LST", feat.lst_c_array, lst_uri),
        ]
        for ltype, arr, uri in layer_map:
            stats = compute_zonal_stats(arr)
            existing_rl = session.execute(
                select(RasterLayer).where(
                    RasterLayer.field_id == field.id,
                    RasterLayer.layer_type == ltype,
                    RasterLayer.date == acq_date,
                )
            ).scalar_one_or_none()
            if existing_rl:
                existing_rl.cog_uri = uri
                existing_rl.satellite = sat_label
                existing_rl.min = stats["min"]
                existing_rl.max = stats["max"]
                existing_rl.provenance_json = {
                    "scene_id": sc["scene_id"],
                    "platform": plat,
                    "provider": "planetary_computer_landsat_c2_l2",
                }
                rl_id = existing_rl.id
            else:
                rl = RasterLayer(
                    org_id=field.org_id,
                    field_id=field.id,
                    layer_type=ltype,
                    satellite=sat_label,
                    date=acq_date,
                    cog_uri=uri,
                    min=stats["min"],
                    max=stats["max"],
                    params_json={"wrs_path": sc["wrs_path"], "wrs_row": sc["wrs_row"]},
                    provenance_json={
                        "scene_id": sc["scene_id"],
                        "platform": plat,
                        "provider": "planetary_computer_landsat_c2_l2",
                    },
                )
                session.add(rl)
                session.flush()
                rl_id = rl.id

            existing_fs = session.execute(
                select(FieldStat).where(FieldStat.layer_id == rl_id)
            ).scalar_one_or_none()
            if existing_fs:
                for k_s, v_s in stats.items():
                    setattr(existing_fs, k_s, v_s)
            else:
                session.add(
                    FieldStat(
                        org_id=field.org_id,
                        field_id=field.id,
                        layer_id=rl_id,
                        date=acq_date,
                        **stats,
                    )
                )

        # Upsert LandsatObservation via uq_landsat_field_date_platform
        acq_dt = datetime.fromisoformat(sc["datetime"]) if sc["datetime"] else None
        vals = {
            "org_id": field.org_id,
            "field_id": field.id,
            "scene_id": sc["scene_id"],
            "acquisition_date": acq_date,
            "acquisition_datetime": acq_dt,
            "platform": plat,
            "wrs_path": sc["wrs_path"],
            "wrs_row": sc["wrs_row"],
            "collection_tier": sc["collection_tier"],
            "cloud_cover_scene_pct": sc["cloud_cover_pct"],
            "sun_elevation_deg": sc["sun_elevation_deg"],
            "optical_resolution_m": 30.0,
            "thermal_native_resolution_m": 100.0,
            "thermal_distributed_resolution_m": 30.0,
            "independent_thermal_pixels_est": feat.independent_thermal_pixels_est,
            "small_field_thermal_warning": feat.small_field_thermal_warning,
            "valid_pixel_pct": feat.valid_pixel_pct,
            "clear_pixel_count": feat.clear_pixel_count,
            "total_pixel_count": feat.total_pixel_count,
            "cloud_masked_pixel_count": feat.cloud_masked_pixel_count,
            "radsat_masked_pixel_count": feat.radsat_masked_pixel_count,
            "st_qa_kelvin_mean": feat.st_qa_kelvin_mean,
            "emissivity_mean": feat.emissivity_mean,
            "blue_mean": feat.blue_mean,
            "green_mean": feat.green_mean,
            "red_mean": feat.red_mean,
            "nir_mean": feat.nir_mean,
            "swir1_mean": feat.swir1_mean,
            "swir2_mean": feat.swir2_mean,
            "ndvi_mean": feat.ndvi_mean,
            "ndvi_median": feat.ndvi_median,
            "ndvi_stddev": feat.ndvi_stddev,
            "evi_mean": feat.evi_mean,
            "evi_median": feat.evi_median,
            "savi_mean": feat.savi_mean,
            "savi_median": feat.savi_median,
            "ndwi_mean": feat.ndwi_mean,
            "ndwi_median": feat.ndwi_median,
            "ndmi_mean": feat.ndmi_mean,
            "ndmi_median": feat.ndmi_median,
            "bsi_mean": feat.bsi_mean,
            "bsi_median": feat.bsi_median,
            "bsi_stddev": feat.bsi_stddev,
            "lst_c_mean": feat.lst_c_mean,
            "lst_c_median": feat.lst_c_median,
            "lst_c_min": feat.lst_c_min,
            "lst_c_max": feat.lst_c_max,
            "lst_c_stddev": feat.lst_c_stddev,
            "lst_k_mean": feat.lst_k_mean,
            "thermal_stress_proxy": feat.thermal_stress_proxy,
            "rgb_cog_uri": rgb_uri,
            "ndvi_cog_uri": ndvi_uri,
            "ndmi_cog_uri": ndmi_uri,
            "lst_cog_uri": lst_uri,
            "provider": "planetary_computer_landsat_c2_l2",
            "preprocessing_summary": preproc_summary,
            "provenance_json": {
                "stac_collection": PC_LANDSAT_COLLECTION,
                "scene_id": sc["scene_id"],
                "wrs_path": sc["wrs_path"],
                "wrs_row": sc["wrs_row"],
                "collection_tier": sc["collection_tier"],
                "sr_scale": 0.0000275,
                "sr_offset": -0.2,
                "st_scale": 0.00341802,
                "st_offset": 149.0,
                "field_area_ha": round(float(field.area_ha), 4) if field.area_ha is not None else None,
                "resampled_30m_intersecting_area_ha": feat.resampled_intersecting_area_ha,
                "native_thermal_pixel_area_equivalents": feat.independent_thermal_pixels_est,
            },
        }
        stmt = pg_insert(LandsatObservation).values(**vals)
        update_cols = {k: stmt.excluded[k] for k in vals if k not in ("org_id", "field_id", "acquisition_date", "platform")}
        stmt = stmt.on_conflict_do_update(
            constraint="uq_landsat_field_date_platform",
            set_=update_cols,
        )
        session.execute(stmt)
        if job is not None:
            complete_step(session, job, "write_cog")
        processed += 1

    _recompute_landsat_deltas(session, field.id)
    session.commit()
    return {"scenes_found": len(scenes), "scenes_processed": processed}


@celery_app.task(bind=True, max_retries=3)
def process_landsat_job(self, job_id: str) -> dict[str, Any]:
    """Celery task wrapper for field Landsat 8/9 C2 L2 retrieval & analysis."""
    from app.models.tables import Field, Job

    with get_db_session() as session:
        job = session.get(Job, uuid.UUID(job_id))
        if not job:
            return {"status": "missing_job"}
        job.status = "running"
        job.started_at = datetime.now(timezone.utc)
        session.commit()

        try:
            field = session.get(Field, job.field_id)
            if not field:
                raise ValueError(f"Field {job.field_id} not found")
            params = job.params_json or {}
            d_from = date.fromisoformat(params["date_from"])
            d_to = date.fromisoformat(params["date_to"])
            max_cc = float(params.get("max_cloud_cover", 80.0))

            res = process_landsat_for_field_sync(
                session, field, d_from, d_to, max_cloud_cover=max_cc, job=job
            )
            job.status = "completed"
            job.finished_at = datetime.now(timezone.utc)
            session.commit()
            return {"status": "completed", **res}
        except Exception as exc:
            logger.exception("landsat_job_failed", job_id=job_id, error=str(exc))
            job.status = "failed"
            job.error = str(exc)[:1000]
            job.finished_at = datetime.now(timezone.utc)
            session.commit()
            if self.request.retries < len(RETRY_DELAYS):
                raise self.retry(exc=exc, countdown=RETRY_DELAYS[self.request.retries])
            return {"status": "failed", "error": str(exc)}
