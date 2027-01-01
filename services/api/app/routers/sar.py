"""Router for Sentinel-1 SAR radar monitoring and multimodal pilot extraction."""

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
from app.core.multimodal_features import build_field_multimodal_snapshot
from app.core.sar_processing import PROVIDER_PREPROCESSING_SPECS, SAR_DISPLAY_CONFIG
from app.middleware.auth import OrgContext, get_org_context, require_roles
from app.models.tables import Field, Job, SarObservation
from app.schemas.sar import (
    SarJobRequest,
    SarJobResponse,
    SarObservationOut,
    SarSceneDiscoveryItem,
    SarTimeSeriesResponse,
)
from app.tasks.sar import discover_sentinel1_scenes
from app.worker import celery_app

router = APIRouter()
_writer = require_roles("owner", "admin")

_SCIENTIFIC_DISCLAIMER = (
    "Sentinel-1 C-band RTC gamma0 backscatter (10 m, CC-BY-4.0 via Planetary Computer). "
    "Dual-pol RVI (4*VH/(VV+VH)) and VV/VH indicators are uncalibrated structural and "
    "surface-dielectric/roughness proxies, NOT direct volumetric soil moisture, crop disease, or soil fertility. "
    "Temporal changes are computed strictly within matching ascending/descending relative orbits."
)


def _sar_tile_url(cog_uri: str | None, layer_key: str) -> str | None:
    if not cog_uri:
        return None
    s3_path = cog_uri.replace("s3://", "/vsis3/") if cog_uri.startswith("s3://") else cog_uri
    cmap, (rmin, rmax) = SAR_DISPLAY_CONFIG[layer_key]
    return (
        f"{settings.titiler_public_url}/cog/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}.png"
        f"?url={quote(s3_path, safe='')}&colormap_name={cmap}&rescale={rmin},{rmax}"
    )


async def _get_field_or_404(
    field_id: uuid.UUID, org_id: uuid.UUID, db: AsyncSession
) -> Field:
    field = await db.get(Field, field_id)
    if not field or field.org_id != org_id or field.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Field not found")
    return field


@router.get("/fields/{field_id}/sar/scenes", response_model=list[SarSceneDiscoveryItem])
async def discover_field_sar_scenes(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    orbit_state: str | None = Query(None, pattern="^(ascending|descending)$"),
):
    """Discover available Sentinel-1 RTC scenes intersecting the field."""
    field = await _get_field_or_404(field_id, ctx.org_id, db)
    d_to = date_to or date.today()
    d_from = date_from or (d_to - timedelta(days=90))
    if d_from > d_to:
        raise HTTPException(status_code=400, detail="date_from must be <= date_to")

    geom_gj = mapping(to_shape(field.geom))
    scenes = discover_sentinel1_scenes(geom_gj, d_from, d_to, orbit_state=orbit_state)
    return [
        SarSceneDiscoveryItem(
            scene_id=s["scene_id"],
            date=s["date"],
            datetime=s["datetime"],
            platform=s["platform"],
            instrument_mode=s["instrument_mode"],
            orbit_state=s["orbit_state"],
            relative_orbit=s["relative_orbit"],
            absolute_orbit=s["absolute_orbit"],
            resolution_m=s["resolution_m"],
            polarizations=s["polarizations"],
        )
        for s in scenes
    ]


@router.post("/fields/{field_id}/jobs/sar", response_model=SarJobResponse, status_code=202)
async def create_sar_job(
    field_id: uuid.UUID,
    payload: SarJobRequest,
    ctx: Annotated[OrgContext, Depends(_writer)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Queue Sentinel-1 SAR RTC processing for a field."""
    await _get_field_or_404(field_id, ctx.org_id, db)
    d_to = payload.date_to or date.today()
    d_from = payload.date_from or (d_to - timedelta(days=90))
    if d_from > d_to:
        raise HTTPException(status_code=400, detail="date_from must be <= date_to")
    if (d_to - d_from).days > 366:
        raise HTTPException(status_code=400, detail="Maximum SAR request range is 366 days")

    job = Job(
        org_id=ctx.org_id,
        field_id=field_id,
        type="sar_fetch",
        status="pending",
        params_json={
            "date_from": d_from.isoformat(),
            "date_to": d_to.isoformat(),
            "orbit_state": payload.orbit_state,
        },
        created_by=ctx.user.id,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    celery_app.send_task("app.tasks.sar.process_sentinel1_job", args=[str(job.id)])

    return SarJobResponse(
        field_id=str(field_id),
        job_id=str(job.id),
        status="accepted",
        message="Sentinel-1 SAR processing job queued.",
    )


@router.get("/fields/{field_id}/sar/timeseries", response_model=SarTimeSeriesResponse)
async def get_field_sar_timeseries(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    orbit_state: str | None = Query(None, pattern="^(ascending|descending)$"),
    relative_orbit: int | None = Query(None),
    limit: int = Query(100, ge=1, le=300),
):
    """Return historical Sentinel-1 backscatter, ratios, RVI, and TiTiler layer URLs."""
    await _get_field_or_404(field_id, ctx.org_id, db)

    stmt = select(SarObservation).where(
        SarObservation.field_id == field_id,
        SarObservation.org_id == ctx.org_id,
    )
    if orbit_state:
        stmt = stmt.where(SarObservation.orbit_state == orbit_state.lower())
    if relative_orbit is not None:
        stmt = stmt.where(SarObservation.relative_orbit == relative_orbit)

    stmt = stmt.order_by(SarObservation.acquisition_date.asc()).limit(limit)
    rows = (await db.execute(stmt)).scalars().all()

    orbits_seen: dict[tuple[str, int | None], int] = {}
    items: list[SarObservationOut] = []
    for r in rows:
        k = (r.orbit_state, r.relative_orbit)
        orbits_seen[k] = orbits_seen.get(k, 0) + 1
        out = SarObservationOut.model_validate(r)
        out.vv_tile_url = _sar_tile_url(r.vv_cog_uri, "vv")
        out.vh_tile_url = _sar_tile_url(r.vh_cog_uri, "vh")
        out.rvi_tile_url = _sar_tile_url(r.rvi_cog_uri, "rvi")
        items.append(out)

    return SarTimeSeriesResponse(
        field_id=str(field_id),
        count=len(items),
        orbits_present=[
            {"orbit_state": k[0], "relative_orbit": k[1], "count": cnt}
            for k, cnt in sorted(orbits_seen.items())
        ],
        provider_info=PROVIDER_PREPROCESSING_SPECS["planetary_computer_s1_rtc"],
        scientific_disclaimer=_SCIENTIFIC_DISCLAIMER,
        items=items,
    )


@router.get("/fields/{field_id}/sar/multimodal-pilot")
async def get_field_multimodal_pilot(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    reference_date: date | None = Query(None),
):
    """Assemble aligned multimodal AI/ML feature vector (S1+S2+Weather+Terrain+Soil)."""
    field = await _get_field_or_404(field_id, ctx.org_id, db)
    return await build_field_multimodal_snapshot(db, field, reference_date=reference_date)
