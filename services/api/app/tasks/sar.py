"""Sentinel-1 SAR RTC discovery, processing, COG writing, and time-series pipeline.

Uses Microsoft Planetary Computer STAC (`sentinel-1-rtc`, CC-BY-4.0) with dynamic
SAS token signing at download time. All geometric and radiometric corrections are
performed upstream; this module applies linear-power 3x3 Lee speckle filtering,
linear -> dB conversion, linear ratios & dual-pol RVI, field clipping, and same-orbit
temporal delta tracking.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import rasterio
from geoalchemy2.shape import to_shape
from pystac_client import Client as STACClient
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely.geometry import mapping
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert

import structlog

from app.core.sar_processing import (
    PROVIDER_PREPROCESSING_SPECS,
    SAR_DISPLAY_CONFIG,
    compute_sar_features,
)
from app.tasks.pipeline import (
    RETRY_DELAYS,
    complete_step,
    compute_target_grid,
    compute_zonal_stats,
    get_db_session,
    update_job_progress,
    write_cog,
)
from app.worker import celery_app

logger = structlog.get_logger()

PC_STAC_URL = os.environ.get(
    "PC_STAC_API_URL", "https://planetarycomputer.microsoft.com/api/stac/v1"
)
PC_S1_COLLECTION = "sentinel-1-rtc"
PC_SAS_TOKEN_URL = (
    "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"
)

_SAS_CACHE: dict[str, Any] = {"token": None, "fetched_at": 0.0}


def _get_pc_sas_token() -> str:
    """Fetch anonymous Planetary Computer SAS query string (cached ~20 min)."""
    now = time.time()
    if _SAS_CACHE["token"] and (now - _SAS_CACHE["fetched_at"]) < 1200:
        return str(_SAS_CACHE["token"])

    req = urllib.request.Request(
        PC_SAS_TOKEN_URL, headers={"User-Agent": "OpenFarm-S1/1.0"}
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    tok = data["token"]
    _SAS_CACHE["token"] = tok
    _SAS_CACHE["fetched_at"] = now
    return tok


def _sign_pc_href(href: str, token: str | None = None) -> str:
    tok = token or _get_pc_sas_token()
    sep = "&" if "?" in href else "?"
    if "sig=" in href:
        return href
    return f"{href}{sep}{tok}"


def discover_sentinel1_scenes(
    field_geom_geojson: dict,
    date_from: date,
    date_to: date,
    orbit_state: str | None = None,
    max_items: int = 120,
) -> list[dict[str, Any]]:
    """Search Planetary Computer `sentinel-1-rtc` catalog & deduplicate same-pass slices."""
    catalog = STACClient.open(PC_STAC_URL)
    search_kwargs: dict[str, Any] = {
        "collections": [PC_S1_COLLECTION],
        "intersects": field_geom_geojson,
        "datetime": f"{date_from.isoformat()}T00:00:00Z/{date_to.isoformat()}T23:59:59Z",
        "max_items": max_items,
    }
    if orbit_state:
        search_kwargs["query"] = {"sat:orbit_state": {"eq": orbit_state.lower()}}

    items = list(catalog.search(**search_kwargs).items())
    logger.info(
        "s1_stac_search_results",
        count=len(items),
        date_from=str(date_from),
        date_to=str(date_to),
        orbit_state=orbit_state,
    )
    if not items:
        return []

    # Deduplicate same (date, orbit_state, relative_orbit) keeping latest slice/processing timestamp
    grouped: dict[tuple[date, str, int | None], dict[str, Any]] = {}
    for item in items:
        props = item.properties or {}
        vv_asset = item.assets.get("vv")
        vh_asset = item.assets.get("vh")
        if not vv_asset or not vh_asset:
            continue
        dt_obj = item.datetime
        acq_date = dt_obj.date() if dt_obj else date_from
        orb = str(props.get("sat:orbit_state") or "unknown").lower()
        rel_orb = props.get("sat:relative_orbit")
        rel_orb_int = int(rel_orb) if rel_orb is not None else None
        key = (acq_date, orb, rel_orb_int)

        proc_dt = str(props.get("s1:processing_datetime") or "")
        entry = {
            "scene_id": item.id,
            "date": acq_date,
            "datetime": dt_obj.isoformat() if dt_obj else None,
            "platform": str(props.get("platform") or "").lower() or None,
            "instrument_mode": str(props.get("sar:instrument_mode") or "IW"),
            "orbit_state": orb,
            "relative_orbit": rel_orb_int,
            "absolute_orbit": int(props["sat:absolute_orbit"])
            if props.get("sat:absolute_orbit") is not None
            else None,
            "resolution_m": float(props.get("sar:pixel_spacing_range") or 10.0),
            "polarizations": props.get("sar:polarizations") or ["VV", "VH"],
            "vv_href": vv_asset.href,
            "vh_href": vh_asset.href,
            "proc_dt": proc_dt,
        }
        if key not in grouped or proc_dt > grouped[key]["proc_dt"]:
            grouped[key] = entry

    return sorted(
        grouped.values(),
        key=lambda x: (x["date"], x["orbit_state"], x["relative_orbit"] or 0),
    )


def _read_sar_band_windowed(
    signed_href: str,
    target_bounds: tuple[float, float, float, float],
    target_shape: tuple[int, int],
    target_transform,
) -> tuple[np.ndarray, float | None]:
    """Read signed Sentinel-1 RTC COG cropped and reprojected onto the field target grid."""
    with rasterio.open(signed_href) as src:
        nodata = float(src.nodata) if src.nodata is not None else -32768.0
        src_bounds = transform_bounds("EPSG:4326", src.crs, *target_bounds)
        window = rasterio.windows.from_bounds(*src_bounds, transform=src.transform)
        window = window.round_offsets().round_lengths()
        # Pad 2-px margin for bilinear reprojection edges
        col_off = max(int(window.col_off) - 2, 0)
        row_off = max(int(window.row_off) - 2, 0)
        col_end = min(int(window.col_off + window.width) + 2, src.width)
        row_end = min(int(window.row_off + window.height) + 2, src.height)
        if col_end <= col_off or row_end <= row_off:
            return np.full(target_shape, np.nan, dtype=np.float32), nodata

        win = rasterio.windows.Window(
            col_off, row_off, col_end - col_off, row_end - row_off
        )
        raw = src.read(1, window=win).astype(np.float32)
        src_transform = src.window_transform(win)

        dst = np.full(target_shape, np.nan, dtype=np.float32)
        reproject(
            source=raw,
            destination=dst,
            src_transform=src_transform,
            src_crs=src.crs,
            dst_transform=target_transform,
            dst_crs="EPSG:4326",
            src_nodata=nodata,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        return dst, nodata


def _recompute_same_orbit_deltas(session, field_id: uuid.UUID) -> None:
    """Compute ΔVV, ΔVH, and ΔRVI strictly across consecutive same-orbit passes."""
    from app.models.tables import SarObservation

    rows = (
        session.execute(
            select(SarObservation)
            .where(SarObservation.field_id == field_id)
            .order_by(
                SarObservation.orbit_state.asc(),
                SarObservation.relative_orbit.asc().nullslast(),
                SarObservation.acquisition_date.asc(),
            )
        )
        .scalars()
        .all()
    )
    prev_by_orbit: dict[tuple[str, int | None], SarObservation] = {}
    for row in rows:
        orb_key = (row.orbit_state, row.relative_orbit)
        prev = prev_by_orbit.get(orb_key)
        if prev is None:
            row.delta_vv_db = None
            row.delta_vh_db = None
            row.delta_rvi = None
        else:
            row.delta_vv_db = (
                round(row.vv_db_mean - prev.vv_db_mean, 4)
                if row.vv_db_mean is not None and prev.vv_db_mean is not None
                else None
            )
            row.delta_vh_db = (
                round(row.vh_db_mean - prev.vh_db_mean, 4)
                if row.vh_db_mean is not None and prev.vh_db_mean is not None
                else None
            )
            row.delta_rvi = (
                round(row.rvi_mean - prev.rvi_mean, 4)
                if row.rvi_mean is not None and prev.rvi_mean is not None
                else None
            )
        prev_by_orbit[orb_key] = row
    session.commit()


def process_sentinel1_for_field_sync(
    session,
    field_id: uuid.UUID,
    date_from: date,
    date_to: date,
    *,
    job=None,
    orbit_state: str | None = None,
) -> dict[str, Any]:
    """Discover, download, preprocess, compute VV/VH/RVI COGs & persist SAR observations."""
    from app.models.tables import Field, FieldStat, RasterLayer, SarObservation

    field = session.get(Field, field_id)
    if not field or field.deleted_at is not None:
        raise ValueError(f"Field not found: {field_id}")

    field_geom = to_shape(field.geom)
    field_geom_geojson = mapping(field_geom)
    target_transform, target_shape, field_mask, buffered_bounds = compute_target_grid(
        field_geom.bounds, field_geom
    )

    if job is not None:
        update_job_progress(session, job, "scene_search")
    scenes = discover_sentinel1_scenes(
        field_geom_geojson, date_from, date_to, orbit_state=orbit_state
    )
    if job is not None:
        complete_step(session, job, "scene_search", {"scene_count": len(scenes)})

    if not scenes:
        return {
            "field_id": str(field_id),
            "scenes_found": 0,
            "scenes_processed": 0,
            "scenes_skipped": 0,
        }

    sas_token = _get_pc_sas_token()
    spec = PROVIDER_PREPROCESSING_SPECS["planetary_computer_s1_rtc"]
    prep_summary = (
        "Upstream PC RTC (orbit RESORB, thermal/border noise removal, radiometric terrain-flattened gamma0 linear); "
        "Downstream OpenFarm (3x3 Lee linear speckle filter ENL=4.4, linear->dB, linear RVI 4*VH/(VV+VH), field clip)."
    )

    processed = 0
    skipped = 0
    org_id_str = str(field.org_id)
    field_id_str = str(field.id)

    for idx, sc in enumerate(scenes):
        if job is not None:
            update_job_progress(
                session,
                job,
                "download_bands",
                {"scene": idx + 1, "total_scenes": len(scenes), "scene_id": sc["scene_id"]},
            )
        try:
            vv_raw, nodata = _read_sar_band_windowed(
                _sign_pc_href(sc["vv_href"], sas_token),
                buffered_bounds,
                target_shape,
                target_transform,
            )
            vh_raw, _ = _read_sar_band_windowed(
                _sign_pc_href(sc["vh_href"], sas_token),
                buffered_bounds,
                target_shape,
                target_transform,
            )
        except Exception as err:
            logger.warning(
                "s1_scene_read_failed",
                scene_id=sc["scene_id"],
                field_id=field_id_str,
                error=str(err),
            )
            skipped += 1
            continue

        if job is not None:
            complete_step(session, job, "download_bands")
            update_job_progress(session, job, "compute_sar")

        res = compute_sar_features(
            vv_raw,
            vh_raw,
            field_mask=field_mask,
            provider="planetary_computer_s1_rtc",
            nodata=nodata,
            apply_speckle_filter=True,
            enl=4.4,
        )
        if res.valid_pixel_pct < 50.0 or res.vv_db_mean is None or res.rvi_mean is None:
            skipped += 1
            continue
        if job is not None:
            complete_step(session, job, "compute_sar")

        # Write COGs for VV (dB), VH (dB), and Dual-Pol RVI
        if job is not None:
            update_job_progress(session, job, "write_cog")
        vv_cog_uri = write_cog(
            res.vv_db_array, target_transform, "EPSG:4326", org_id_str, field_id_str, sc["date"], "vv"
        )
        vh_cog_uri = write_cog(
            res.vh_db_array, target_transform, "EPSG:4326", org_id_str, field_id_str, sc["date"], "vh"
        )
        rvi_cog_uri = write_cog(
            res.rvi_array, target_transform, "EPSG:4326", org_id_str, field_id_str, sc["date"], "rvi"
        )
        if job is not None:
            complete_step(session, job, "write_cog")

        # Upsert RasterLayer + FieldStat for VV, VH, RVI (satellite = "S1")
        for layer_type, arr, uri in (
            ("VV", res.vv_db_array, vv_cog_uri),
            ("VH", res.vh_db_array, vh_cog_uri),
            ("RVI", res.rvi_array, rvi_cog_uri),
        ):
            zstats = compute_zonal_stats(arr)
            layer_vals = dict(
                org_id=field.org_id,
                field_id=field.id,
                layer_type=layer_type,
                satellite="S1",
                date=sc["date"],
                cog_uri=uri,
                min=zstats["min"],
                max=zstats["max"],
                params_json={
                    "orbit_state": sc["orbit_state"],
                    "relative_orbit": sc["relative_orbit"],
                    "polarizations": sc["polarizations"],
                    "speckle_filter": "lee_3x3_linear_enl_4.4",
                },
                provenance_json={
                    "scene_id": sc["scene_id"],
                    "provider": "planetary_computer_s1_rtc",
                    "licence": spec["licence"],
                    "backscatter_convention": spec["backscatter_convention"],
                    "platform": sc["platform"],
                    "instrument_mode": sc["instrument_mode"],
                    "relative_orbit": sc["relative_orbit"],
                    "absolute_orbit": sc["absolute_orbit"],
                    "processed_at": datetime.now(timezone.utc).isoformat(),
                    "pipeline_version": "s1-1.0.0",
                },
            )
            layer_id = session.execute(
                pg_insert(RasterLayer)
                .values(**layer_vals)
                .on_conflict_do_update(
                    constraint="uq_raster_field_date_type",
                    set_={
                        "satellite": "S1",
                        "cog_uri": uri,
                        "min": zstats["min"],
                        "max": zstats["max"],
                        "params_json": layer_vals["params_json"],
                        "provenance_json": layer_vals["provenance_json"],
                    },
                )
                .returning(RasterLayer.id)
            ).scalar_one()

            existing_stat = session.execute(
                select(FieldStat).where(FieldStat.layer_id == layer_id)
            ).scalar_one_or_none()
            if existing_stat:
                for k in ("mean", "median", "min", "max", "p10", "p90", "stddev", "quality_score"):
                    setattr(existing_stat, k, zstats[k])
            else:
                session.add(
                    FieldStat(
                        org_id=field.org_id,
                        field_id=field.id,
                        layer_id=layer_id,
                        date=sc["date"],
                        **zstats,
                    )
                )

        # Upsert rich SAR observation row (idempotent by field + date + orbit_state + relative_orbit)
        acq_dt = datetime.fromisoformat(sc["datetime"]) if sc.get("datetime") else None
        sar_vals = dict(
            org_id=field.org_id,
            field_id=field.id,
            scene_id=sc["scene_id"],
            acquisition_date=sc["date"],
            acquisition_datetime=acq_dt,
            platform=sc["platform"],
            instrument_mode=sc["instrument_mode"],
            orbit_state=sc["orbit_state"],
            relative_orbit=sc["relative_orbit"],
            absolute_orbit=sc["absolute_orbit"],
            incidence_angle_deg=None,  # PC STAC omits scene angle; never fabricated
            spatial_resolution_m=sc["resolution_m"],
            polarizations=",".join(sc["polarizations"]),
            vv_linear_mean=res.vv_linear_mean,
            vh_linear_mean=res.vh_linear_mean,
            vv_db_mean=res.vv_db_mean,
            vv_db_median=res.vv_db_median,
            vv_db_stddev=res.vv_db_stddev,
            vh_db_mean=res.vh_db_mean,
            vh_db_median=res.vh_db_median,
            vh_db_stddev=res.vh_db_stddev,
            vv_vh_ratio_linear=res.vv_vh_ratio_linear,
            vh_vv_ratio_linear=res.vh_vv_ratio_linear,
            vv_vh_diff_db=res.vv_vh_diff_db,
            rvi_mean=res.rvi_mean,
            rvi_median=res.rvi_median,
            rvi_p10=res.rvi_p10,
            rvi_p90=res.rvi_p90,
            rvi_stddev=res.rvi_stddev,
            valid_pixel_pct=res.valid_pixel_pct,
            radar_vegetation_proxy=res.radar_vegetation_proxy,
            radar_moisture_proxy=res.radar_moisture_proxy,
            vv_cog_uri=vv_cog_uri,
            vh_cog_uri=vh_cog_uri,
            rvi_cog_uri=rvi_cog_uri,
            provider="planetary_computer_s1_rtc",
            preprocessing_summary=prep_summary,
            speckle_filter="lee_3x3_linear_enl_4.4",
            provenance_json={
                "scene_id": sc["scene_id"],
                "stac_collection": PC_S1_COLLECTION,
                "licence": spec["licence"],
                "upstream_steps": spec["applied_upstream"],
                "downstream_steps": spec["applied_downstream"],
                "vv_asset_base": sc["vv_href"].split("?")[0],
                "vh_asset_base": sc["vh_href"].split("?")[0],
                "angle_note": "PC S1-RTC applies terrain-flattened gamma0 normalization; per-pixel incidence angle omitted in STAC metadata.",
                "pipeline_version": "s1-1.0.0",
            },
        )
        session.execute(
            pg_insert(SarObservation)
            .values(**sar_vals)
            .on_conflict_do_update(
                constraint="uq_sar_field_date_orbit",
                set_={
                    k: v
                    for k, v in sar_vals.items()
                    if k not in ("org_id", "field_id", "acquisition_date", "orbit_state", "relative_orbit")
                },
            )
        )
        session.commit()
        processed += 1

    _recompute_same_orbit_deltas(session, field_id)
    if job is not None:
        complete_step(session, job, "complete", {"scenes_processed": processed})

    return {
        "field_id": field_id_str,
        "scenes_found": len(scenes),
        "scenes_processed": processed,
        "scenes_skipped": skipped,
    }


@celery_app.task(
    name="app.tasks.sar.process_sentinel1_job",
    bind=True,
    max_retries=3,
    time_limit=1800,
    soft_time_limit=1500,
)
def process_sentinel1_job(self, job_id: str) -> dict[str, Any]:
    """Celery task: retrieve and preprocess Sentinel-1 SAR RTC scenes for a field."""
    from app.models.tables import Job

    session = get_db_session()
    try:
        job = session.get(Job, uuid.UUID(job_id))
        if not job:
            return {"job_id": job_id, "status": "error", "detail": "Job not found"}

        job.status = "running"
        job.started_at = datetime.now(timezone.utc)
        job.progress_json = {"current_step": "scene_search", "steps": {}}
        session.commit()

        params = job.params_json or {}
        d_to = date.fromisoformat(params["date_to"]) if params.get("date_to") else date.today()
        d_from = (
            date.fromisoformat(params["date_from"])
            if params.get("date_from")
            else (d_to - timedelta(days=90))
        )
        orbit_state = params.get("orbit_state")

        result = process_sentinel1_for_field_sync(
            session,
            job.field_id,
            d_from,
            d_to,
            job=job,
            orbit_state=orbit_state,
        )
        job.status = "completed"
        job.finished_at = datetime.now(timezone.utc)
        session.commit()
        return {"job_id": job_id, "status": "completed", **result}
    except Exception as exc:
        logger.exception("sar_job_failed", job_id=job_id, error=str(exc))
        try:
            job = session.get(Job, uuid.UUID(job_id))
            if job:
                job.status = "failed"
                job.error = str(exc)
                job.finished_at = datetime.now(timezone.utc)
                session.commit()
        except Exception:
            pass
        retry_idx = min(self.request.retries, len(RETRY_DELAYS) - 1)
        raise self.retry(exc=exc, countdown=RETRY_DELAYS[retry_idx])
    finally:
        session.close()
