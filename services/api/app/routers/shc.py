"""Router for India Soil Health Card (SHC) datasets.

Provides hierarchical state/district/village aggregate queries, GPS point
sample queries from SLUSI/Bharat Atlas, AI/ML-ready nutrient exports, and
field-proximity context kept separate from SoilGrids 250 m & WoSIS.
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from geoalchemy2 import Geography
from geoalchemy2.shape import to_shape
from sqlalchemy import cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.shc_etl import ML_SUITABILITY_ASSESSMENT
from app.core.shc_service import (
    get_field_shc_context,
    get_shc_overview,
    list_shc_districts,
    list_shc_states,
)
from app.middleware.auth import CurrentUser, OrgContext, get_current_user, get_org_context
from app.models.tables import Field, ShcSample, ShcVillageAggregate
from app.schemas.shc import (
    ShcDistrictOut,
    ShcFieldContextOut,
    ShcOverviewOut,
    ShcSampleOut,
    ShcSamplesPageOut,
    ShcStateOut,
    ShcVillageAggregateOut,
    ShcVillagesPageOut,
)

router = APIRouter()


@router.get("/shc/summary", response_model=ShcOverviewOut)
async def shc_summary(
    _user: Annotated[CurrentUser, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Return national SHC dataset coverage, sources, and P/K ML suitability analysis."""
    return await get_shc_overview(db)


@router.get("/shc/states", response_model=list[ShcStateOut])
async def shc_states(
    _user: Annotated[CurrentUser, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """List Indian states/UTs with SLUSI sample and village aggregate counts."""
    return await list_shc_states(db)


@router.get("/shc/districts", response_model=list[ShcDistrictOut])
async def shc_districts(
    _user: Annotated[CurrentUser, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    state_code: str | None = Query(None),
    cycle: str | None = Query(None),
):
    """List district-level SHC summaries filtered by state_code and/or cycle."""
    return await list_shc_districts(db, state_code=state_code, cycle=cycle)


@router.get("/shc/villages", response_model=ShcVillagesPageOut)
async def shc_villages(
    _user: Annotated[CurrentUser, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    state_code: str | None = Query(None),
    district_code: str | None = Query(None),
    year: str | None = Query(None),
    q: str | None = Query(None, description="Substring match on village_name or block_name"),
    limit: int = Query(50, ge=1, le=250),
    offset: int = Query(0, ge=0),
):
    """Retrieve DAC village-level nutrient aggregate records (has_gps=false)."""
    filters = []
    if state_code:
        filters.append(ShcVillageAggregate.state_code == state_code.strip())
    if district_code:
        filters.append(ShcVillageAggregate.district_code == district_code.strip())
    if year:
        filters.append(ShcVillageAggregate.year == year.strip())
    if q:
        pat = f"%{q.strip()}%"
        filters.append(
            ShcVillageAggregate.village_name.ilike(pat)
            | ShcVillageAggregate.block_name.ilike(pat)
        )

    total = int(
        (
            await db.execute(
                select(func.count(ShcVillageAggregate.id)).where(*filters)
            )
        ).scalar()
        or 0
    )
    items = (
        await db.execute(
            select(ShcVillageAggregate)
            .where(*filters)
            .order_by(
                ShcVillageAggregate.year.desc(),
                ShcVillageAggregate.state_name.asc(),
                ShcVillageAggregate.district_name.asc(),
                ShcVillageAggregate.village_name.asc(),
            )
            .limit(limit)
            .offset(offset)
        )
    ).scalars().all()

    return ShcVillagesPageOut(
        total=total,
        limit=limit,
        offset=offset,
        items=[ShcVillageAggregateOut.model_validate(x) for x in items],
    )


@router.get("/shc/samples", response_model=ShcSamplesPageOut)
async def shc_samples(
    _user: Annotated[CurrentUser, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    state_code: str | None = Query(None),
    district_code: str | None = Query(None),
    village: str | None = Query(None),
    cycle: str | None = Query(None),
    ml_eligible_only: bool = Query(False),
    latitude: float | None = Query(None, ge=6.0, le=38.0),
    longitude: float | None = Query(None, ge=67.0, le=98.5),
    radius_km: float = Query(15.0, ge=0.5, le=100.0),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Query cleaned GPS-referenced SLUSI Soil Health Card observations."""
    filters = []
    if state_code:
        filters.append(ShcSample.state_code == state_code.strip())
    if district_code:
        filters.append(ShcSample.district_code == district_code.strip())
    if village:
        filters.append(ShcSample.village_name.ilike(f"%{village.strip()}%"))
    if cycle:
        filters.append(ShcSample.cycle == cycle.strip())
    if ml_eligible_only:
        filters.append(ShcSample.ml_base_eligible.is_(True))

    if latitude is not None and longitude is not None:
        pt_geom = func.ST_SetSRID(func.ST_MakePoint(longitude, latitude), 4326)
        pt_geog = cast(pt_geom, Geography)
        deg_buf = max(0.05, radius_km / 95.0)
        filters.append(func.ST_DWithin(ShcSample.geom, pt_geom, deg_buf))
        filters.append(
            func.ST_DWithin(cast(ShcSample.geom, Geography), pt_geog, radius_km * 1000.0)
        )
        stmt = (
            select(ShcSample)
            .where(*filters)
            .order_by(func.ST_Distance(cast(ShcSample.geom, Geography), pt_geog).asc())
            .limit(limit)
            .offset(offset)
        )
    else:
        stmt = (
            select(ShcSample)
            .where(*filters)
            .order_by(ShcSample.slusi_id.asc())
            .limit(limit)
            .offset(offset)
        )

    rows = (await db.execute(stmt)).scalars().all()
    return ShcSamplesPageOut(
        limit=limit,
        offset=offset,
        returned=len(rows),
        ml_suitability=ML_SUITABILITY_ASSESSMENT,
        items=[ShcSampleOut.model_validate(r) for r in rows],
    )


@router.get("/fields/{field_id}/soil/shc-context", response_model=ShcFieldContextOut)
async def field_shc_context(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    radius_km: float = Query(25.0, ge=1.0, le=100.0),
):
    """Return nearby SLUSI SHC points and matching village aggregates for a field."""
    field = await db.get(Field, field_id)
    if not field or field.org_id != ctx.org_id or field.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Field not found")

    centroid = to_shape(field.geom).centroid
    lat, lon = float(centroid.y), float(centroid.x)

    res = await get_field_shc_context(
        db, latitude=lat, longitude=lon, radius_km=radius_km
    )
    return ShcFieldContextOut(
        field_id=str(field_id),
        field_centroid={"latitude": round(lat, 6), "longitude": round(lon, 6)},
        **res,
    )
