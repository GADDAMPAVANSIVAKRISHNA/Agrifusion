"""Router for ISRIC WoSIS India measured reference soil datasets.

Explicitly separated from field-level SoilGrids 250 m estimates (`/soil`).
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from geoalchemy2.shape import to_shape
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.database import get_db
from app.core.wosis_service import (
    REGIONAL_REFERENCE_DISCLAIMER,
    find_nearby_wosis_profiles,
    get_wosis_summary_stats,
)
from app.middleware.auth import CurrentUser, OrgContext, get_current_user, get_org_context
from app.models.tables import Field, WosisMlHorizon, WosisObservation, WosisProfile
from app.schemas.wosis import (
    WosisDatasetSummaryOut,
    WosisMlHorizonOut,
    WosisMlHorizonsPageOut,
    WosisNearbyResponse,
    WosisProfileDetailOut,
    WosisProfileSummaryOut,
)

router = APIRouter()


@router.get("/wosis/summary", response_model=WosisDatasetSummaryOut)
async def get_wosis_summary(
    _user: Annotated[CurrentUser, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Return summary coverage, positional uncertainty stats, and licensing for WoSIS India."""
    return await get_wosis_summary_stats(db)


@router.get("/wosis/profiles", response_model=list[WosisProfileSummaryOut])
async def list_wosis_profiles(
    _user: Annotated[CurrentUser, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    dataset_code: str | None = Query(None),
    spatial_eligible_only: bool = Query(
        False, description="If true, exclude profiles with >100 m positional uncertainty"
    ),
    min_year: int | None = Query(None, ge=1900, le=2100),
    limit: int = Query(50, ge=1, le=250),
    offset: int = Query(0, ge=0),
):
    """List verified ISRIC WoSIS India soil profiles with uncertainty flags."""
    stmt = select(WosisProfile)
    if dataset_code:
        stmt = stmt.where(WosisProfile.dataset_code == dataset_code)
    if spatial_eligible_only:
        stmt = stmt.where(WosisProfile.is_location_uncertain.is_(False))
    if min_year is not None:
        stmt = stmt.where(WosisProfile.sampling_year >= min_year)

    stmt = (
        stmt.order_by(WosisProfile.wosis_profile_id.asc())
        .limit(limit)
        .offset(offset)
    )
    rows = (await db.execute(stmt)).scalars().all()
    return rows


@router.get("/wosis/profiles/{wosis_profile_id}", response_model=WosisProfileDetailOut)
async def get_wosis_profile(
    wosis_profile_id: int,
    _user: Annotated[CurrentUser, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Return a single WoSIS India profile with all method-distinguished lab observations."""
    res = await db.execute(
        select(WosisProfile)
        .options(selectinload(WosisProfile.observations))
        .where(WosisProfile.wosis_profile_id == wosis_profile_id)
    )
    profile = res.scalar_one_or_none()
    if not profile:
        raise HTTPException(status_code=404, detail="WoSIS profile not found")

    profile.observations.sort(
        key=lambda o: (o.upper_depth_cm, o.lower_depth_cm, o.wosis_layer_id, o.property_code)
    )
    return profile


@router.get("/wosis/ml-horizons", response_model=WosisMlHorizonsPageOut)
async def list_wosis_ml_horizons(
    _user: Annotated[CurrentUser, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    spatial_eligible_only: bool = Query(
        False, description="Exclude records flagged is_location_uncertain (>1 km / >10 km)"
    ),
    require_soc: bool = Query(False),
    require_ph: bool = Query(False),
    require_nitrogen: bool = Query(False),
    require_texture: bool = Query(False),
    max_upper_depth_cm: float | None = Query(None, ge=0),
    limit: int = Query(100, ge=1, le=1200),
    offset: int = Query(0, ge=0),
):
    """Return joined, null-preserving WoSIS India horizon features for AI/ML pipelines."""
    filters = []
    if spatial_eligible_only:
        filters.append(WosisMlHorizon.ml_spatial_eligible.is_(True))
    if require_soc:
        filters.append(WosisMlHorizon.has_soc.is_(True))
    if require_ph:
        filters.append(WosisMlHorizon.has_ph.is_(True))
    if require_nitrogen:
        filters.append(WosisMlHorizon.has_nitrogen.is_(True))
    if require_texture:
        filters.append(WosisMlHorizon.has_texture.is_(True))
    if max_upper_depth_cm is not None:
        filters.append(WosisMlHorizon.upper_depth_cm <= max_upper_depth_cm)

    total_stmt = select(func.count(WosisMlHorizon.id)).where(*filters)
    total = int((await db.execute(total_stmt)).scalar() or 0)

    items_stmt = (
        select(WosisMlHorizon)
        .where(*filters)
        .order_by(
            WosisMlHorizon.wosis_profile_id.asc(),
            WosisMlHorizon.upper_depth_cm.asc(),
            WosisMlHorizon.wosis_layer_id.asc(),
        )
        .limit(limit)
        .offset(offset)
    )
    items = (await db.execute(items_stmt)).scalars().all()

    return WosisMlHorizonsPageOut(
        total=total,
        limit=limit,
        offset=offset,
        spatial_eligible_only=spatial_eligible_only,
        items=[WosisMlHorizonOut.model_validate(x) for x in items],
    )


@router.get(
    "/fields/{field_id}/soil/wosis-nearby",
    response_model=WosisNearbyResponse,
)
async def get_nearby_wosis_for_field(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    radius_km: float = Query(300.0, ge=1.0, le=2000.0),
    spatial_eligible_only: bool = Query(False),
    limit: int = Query(10, ge=1, le=50),
):
    """Find nearest regional ISRIC WoSIS profiles around a field without mixing with SoilGrids."""
    field = await db.get(Field, field_id)
    if not field or field.org_id != ctx.org_id or field.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Field not found")

    centroid = to_shape(field.geom).centroid
    lat, lon = float(centroid.y), float(centroid.x)
    nearby = await find_nearby_wosis_profiles(
        db,
        latitude=lat,
        longitude=lon,
        radius_km=radius_km,
        spatial_eligible_only=spatial_eligible_only,
        limit=limit,
    )

    return WosisNearbyResponse(
        field_id=str(field_id),
        field_centroid={"latitude": round(lat, 6), "longitude": round(lon, 6)},
        radius_km=radius_km,
        spatial_eligible_only=spatial_eligible_only,
        count=len(nearby),
        separation_notice=REGIONAL_REFERENCE_DISCLAIMER,
        nearby_profiles=nearby,
    )
