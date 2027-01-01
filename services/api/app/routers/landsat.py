"""Router for Landsat 8/9 Collection 2 L2 monitoring, thermal LST, and multimodal snapshot."""

from __future__ import annotations

import uuid
from datetime import date, timedelta
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query
from geoalchemy2.shape import to_shape
from shapely.geometry import mapping
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.core.landsat_processing import (
    LANDSAT_DISPLAY_CONFIG,
    PROVIDER_LANDSAT_SPECS,
)
from app.core.multimodal_features import build_field_multimodal_snapshot
from app.middleware.auth import OrgContext, get_org_context, require_roles
from app.models.tables import Field, Job, LandsatObservation
from app.schemas.landsat import (
    LandsatJobRequest,
    LandsatJobResponse,
    LandsatObservationOut,
    LandsatSceneDiscoveryItem,
    LandsatTimeSeriesResponse,
)
from app.tasks.landsat import discover_landsat_scenes
from app.worker import celery_app

router = APIRouter()
_writer = require_roles("owner", "admin")

_SCIENTIFIC_DISCLAIMER = (
    "Landsat 8 & 9 Collection 2 Level-2 Surface Reflectance (30 m) and Surface Temperature "
    "ST_B10 (~100 m native TIRS resolution distributed on a 30 m grid; USGS/Planetary Computer). "
    "Radiometric Land Surface Temperature (LST) is NOT air temperature or direct crop canopy temperature, "
    "and thermal/vegetation indicators are uncalibrated proxies rather than standalone crop disease or "
    "heat-stress diagnoses. Small fields (< 3 ha / < 3 independent 100 m thermal pixels) are subject to "
    "boundary mixed-pixel effects."
)


def _landsat_tile_url(cog_uri: str | None, layer_key: str) -> str | None:
    if not cog_uri:
        return None
    s3_path = cog_uri.replace("s3://", "/vsis3/") if cog_uri.startswith("s3://") else cog_uri
    cmap, rng = LANDSAT_DISPLAY_CONFIG[layer_key]
    base = (
        f"{settings.titiler_public_url}/cog/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}.png"
        f"?url={quote(s3_path, safe='')}"
    )
    if cmap and rng:
        return f"{base}&colormap_name={cmap}&rescale={rng[0]},{rng[1]}"
    return base


async def _get_field_or_404(
    field_id: uuid.UUID, org_id: uuid.UUID, db: AsyncSession
) -> Field:
    field = await db.get(Field, field_id)
    if not field or field.org_id != org_id or field.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Field not found")
    return field


@router.get("/fields/{field_id}/landsat/scenes", response_model=list[LandsatSceneDiscoveryItem])
async def discover_field_landsat_scenes(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    max_cloud_cover: float = Query(80.0, ge=0.0, le=100.0),
):
    """Discover available Landsat 8/9 C2 L2 scenes intersecting the field."""
    field = await _get_field_or_404(field_id, ctx.org_id, db)
    d_to = date_to or date.today()
    d_from = date_from or (d_to - timedelta(days=120))
    if d_from > d_to:
        raise HTTPException(status_code=400, detail="date_from must be <= date_to")

    geom_gj = mapping(to_shape(field.geom))
    scenes = discover_landsat_scenes(
        geom_gj, d_from, d_to, max_cloud_cover=max_cloud_cover
    )
    return [
        LandsatSceneDiscoveryItem(
            scene_id=s["scene_id"],
            date=s["date"],
            datetime=s["datetime"],
            platform=s["platform"],
            wrs_path=s["wrs_path"],
            wrs_row=s["wrs_row"],
            collection_tier=s["collection_tier"],
            cloud_cover_pct=s["cloud_cover_pct"],
            sun_elevation_deg=s["sun_elevation_deg"],
        )
        for s in scenes
    ]


@router.post("/fields/{field_id}/jobs/landsat", response_model=LandsatJobResponse, status_code=202)
async def create_landsat_job(
    field_id: uuid.UUID,
    payload: LandsatJobRequest,
    ctx: Annotated[OrgContext, Depends(_writer)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Queue Landsat 8/9 Collection 2 L2 processing for a field."""
    await _get_field_or_404(field_id, ctx.org_id, db)
    d_to = payload.date_to or date.today()
    d_from = payload.date_from or (d_to - timedelta(days=120))
    if d_from > d_to:
        raise HTTPException(status_code=400, detail="date_from must be <= date_to")
    if (d_to - d_from).days > 366:
        raise HTTPException(status_code=400, detail="Maximum Landsat request range is 366 days")

    job = Job(
        org_id=ctx.org_id,
        field_id=field_id,
        type="landsat_fetch",
        status="pending",
        params_json={
            "date_from": d_from.isoformat(),
            "date_to": d_to.isoformat(),
            "max_cloud_cover": payload.max_cloud_cover,
        },
        created_by=ctx.user.id,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    celery_app.send_task("app.tasks.landsat.process_landsat_job", args=[str(job.id)])

    return LandsatJobResponse(
        field_id=str(field_id),
        job_id=str(job.id),
        status="accepted",
        message="Landsat 8/9 Collection 2 L2 processing job queued.",
    )


@router.get("/fields/{field_id}/landsat/timeseries", response_model=LandsatTimeSeriesResponse)
async def get_field_landsat_timeseries(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    platform: str | None = Query(None, pattern="^(landsat-8|landsat-9)$"),
    limit: int = Query(100, ge=1, le=300),
):
    """Return historical Landsat 8/9 SR, vegetation indices, LST, QA metrics, and tile URLs."""
    field = await _get_field_or_404(field_id, ctx.org_id, db)

    stmt = select(LandsatObservation).where(
        LandsatObservation.field_id == field_id,
        LandsatObservation.org_id == ctx.org_id,
    )
    if platform:
        stmt = stmt.where(LandsatObservation.platform == platform.lower())

    rows = (
        await db.execute(
            stmt.order_by(LandsatObservation.acquisition_date.asc(), LandsatObservation.platform.asc()).limit(limit)
        )
    ).scalars().all()

    plat_counts: dict[str, int] = {}
    items: list[LandsatObservationOut] = []

    for r in rows:
        plat_counts[r.platform] = plat_counts.get(r.platform, 0) + 1
        items.append(
            LandsatObservationOut(
                id=r.id,
                field_id=r.field_id,
                scene_id=r.scene_id,
                acquisition_date=r.acquisition_date,
                acquisition_datetime=r.acquisition_datetime,
                platform=r.platform,
                wrs_path=r.wrs_path,
                wrs_row=r.wrs_row,
                collection_tier=r.collection_tier,
                cloud_cover_scene_pct=r.cloud_cover_scene_pct,
                sun_elevation_deg=r.sun_elevation_deg,
                optical_resolution_m=r.optical_resolution_m,
                thermal_native_resolution_m=r.thermal_native_resolution_m,
                thermal_distributed_resolution_m=r.thermal_distributed_resolution_m,
                independent_thermal_pixels_est=r.independent_thermal_pixels_est,
                small_field_thermal_warning=r.small_field_thermal_warning,
                valid_pixel_pct=r.valid_pixel_pct,
                clear_pixel_count=r.clear_pixel_count,
                total_pixel_count=r.total_pixel_count,
                cloud_masked_pixel_count=r.cloud_masked_pixel_count,
                radsat_masked_pixel_count=r.radsat_masked_pixel_count,
                st_qa_kelvin_mean=r.st_qa_kelvin_mean,
                emissivity_mean=r.emissivity_mean,
                blue_mean=r.blue_mean,
                green_mean=r.green_mean,
                red_mean=r.red_mean,
                nir_mean=r.nir_mean,
                swir1_mean=r.swir1_mean,
                swir2_mean=r.swir2_mean,
                ndvi_mean=r.ndvi_mean,
                ndvi_median=r.ndvi_median,
                ndvi_stddev=r.ndvi_stddev,
                evi_mean=r.evi_mean,
                evi_median=r.evi_median,
                savi_mean=r.savi_mean,
                savi_median=r.savi_median,
                ndwi_mean=r.ndwi_mean,
                ndwi_median=r.ndwi_median,
                ndmi_mean=r.ndmi_mean,
                ndmi_median=r.ndmi_median,
                bsi_mean=r.bsi_mean,
                bsi_median=r.bsi_median,
                bsi_stddev=r.bsi_stddev,
                lst_c_mean=r.lst_c_mean,
                lst_c_median=r.lst_c_median,
                lst_c_min=r.lst_c_min,
                lst_c_max=r.lst_c_max,
                lst_c_stddev=r.lst_c_stddev,
                lst_k_mean=r.lst_k_mean,
                delta_ndvi=r.delta_ndvi,
                delta_ndmi=r.delta_ndmi,
                delta_lst_c=r.delta_lst_c,
                thermal_stress_proxy=r.thermal_stress_proxy,
                rgb_tile_url=_landsat_tile_url(r.rgb_cog_uri, "landsat_rgb"),
                ndvi_tile_url=_landsat_tile_url(r.ndvi_cog_uri, "landsat_ndvi"),
                ndmi_tile_url=_landsat_tile_url(r.ndmi_cog_uri, "landsat_ndmi"),
                lst_tile_url=_landsat_tile_url(r.lst_cog_uri, "landsat_lst"),
                provider=r.provider,
                preprocessing_summary=r.preprocessing_summary,
                provenance_json=r.provenance_json,
                created_at=r.created_at,
            )
        )

    latest_clear = next(
        (x for x in reversed(items) if (x.valid_pixel_pct or 0.0) >= 20.0),
        items[-1] if items else None,
    )
    field_small_warning = bool(
        (field.area_ha is not None and float(field.area_ha) < 3.0)
        or (latest_clear is not None and latest_clear.small_field_thermal_warning)
    )

    return LandsatTimeSeriesResponse(
        field_id=str(field_id),
        field_area_ha=round(float(field.area_ha), 2) if field.area_ha is not None else None,
        count=len(items),
        platforms_present=[{"platform": k, "count": v} for k, v in sorted(plat_counts.items())],
        small_field_thermal_warning=field_small_warning,
        scientific_disclaimer=_SCIENTIFIC_DISCLAIMER,
        provider_specs=PROVIDER_LANDSAT_SPECS,
        items=items,
    )


@router.get("/fields/{field_id}/landsat/multimodal-pilot")
async def get_field_landsat_multimodal_pilot(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    reference_date: date | None = Query(None),
):
    """Return full multimodal ML feature vector (S1 + S2 + Landsat C2 + Soil + Weather + DEM)."""
    field = await _get_field_or_404(field_id, ctx.org_id, db)
    return await build_field_multimodal_snapshot(db, field, reference_date=reference_date)
