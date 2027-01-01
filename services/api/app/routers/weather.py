"""Weather router - field weather data, summary, backfill."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query
from geoalchemy2.shape import to_shape
from shapely.geometry import mapping
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.core.logging import logger
from app.core.terrain_features import (
    TERRAIN_SOURCE_SPECS,
    extract_terrain_for_geometry_sync,
)
from app.core.weather_features import (
    DEFAULT_WEATHER_WINDOWS,
    WEATHER_SOURCE_SPECS,
    compute_multi_window_features,
    fetch_historical_archive_daily_sync,
)
from app.middleware.auth import OrgContext, get_org_context, require_roles
from app.models.tables import Farm, Field, FieldTerrain, WeatherDaily
from app.schemas.weather import (
    FieldTerrainOut,
    WeatherBackfillRequest,
    WeatherBackfillResponse,
    WeatherDailyOut,
    WeatherForecastDay,
    WeatherLocation,
    WeatherResponse,
    WeatherSummaryOut,
    WeatherWindowsResponse,
)

router = APIRouter()

_writer = require_roles("owner", "admin", "member")

# Daily variables requested from Open-Meteo forecast API
_FORECAST_VARIABLES = [
    "temperature_2m_min",
    "temperature_2m_max",
    "temperature_2m_mean",
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "wind_speed_10m_max",
    "cloud_cover_mean",
]


async def _get_field_or_404(
    field_id: uuid.UUID,
    org_id: uuid.UUID,
    db: AsyncSession,
) -> Field:
    field = await db.get(Field, field_id)
    if not field or field.org_id != org_id or field.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Field not found")
    return field


def _resolve_tz(tz_name: str | None) -> str:
    if not tz_name:
        return "UTC"
    try:
        ZoneInfo(tz_name)
        return tz_name
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        return "UTC"


async def _fetch_forecast(
    latitude: float, longitude: float, days: int = 7, tz_name: str = "UTC"
) -> list[WeatherForecastDay]:
    """Fetch forecast from Open-Meteo (async, for API layer)."""
    params: dict = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": ",".join(_FORECAST_VARIABLES),
        "forecast_days": days,
        "timezone": _resolve_tz(tz_name),
        "models": "best_match",
    }
    if settings.open_meteo_api_key:
        params["apikey"] = settings.open_meteo_api_key

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(settings.open_meteo_forecast_url, params=params)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPError:
        logger.warning("weather_forecast_fetch_failed", lat=latitude, lon=longitude)
        return []

    daily = data.get("daily")
    if not daily or "time" not in daily:
        return []

    forecast = []
    today = date.today()
    for i, date_str in enumerate(daily["time"]):
        d = date.fromisoformat(date_str)
        if d <= today:
            continue  # Only future dates
        forecast.append(
            WeatherForecastDay(
                date=d,
                temperature_2m_min=_safe_get(daily, "temperature_2m_min", i),
                temperature_2m_max=_safe_get(daily, "temperature_2m_max", i),
                temperature_2m_mean=_safe_get(daily, "temperature_2m_mean", i),
                precipitation_sum=_safe_get(daily, "precipitation_sum", i),
                et0_fao_mm=_safe_get(daily, "et0_fao_evapotranspiration", i),
                wind_speed_10m_max=_safe_get(daily, "wind_speed_10m_max", i),
                cloud_cover_mean=_safe_int(daily, "cloud_cover_mean", i),
            )
        )
    return forecast


def _safe_get(daily: dict, key: str, idx: int) -> float | None:
    values = daily.get(key)
    if values and idx < len(values):
        return values[idx]
    return None


def _safe_int(daily: dict, key: str, idx: int) -> int | None:
    val = _safe_get(daily, key, idx)
    return int(val) if val is not None else None


@router.get("/fields/{field_id}/weather", response_model=WeatherResponse)
async def get_field_weather(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    start_date: date = Query(..., description="Start date (ISO 8601)"),
    end_date: date = Query(..., description="End date (ISO 8601)"),
    include_forecast: bool = Query(True, description="Include 7-day forecast"),
):
    """Get weather data for a field within a date range."""
    field = await _get_field_or_404(field_id, ctx.org_id, db)
    farm = await db.get(Farm, field.farm_id)
    farm_tz = _resolve_tz(farm.timezone if farm else None)

    # Validate date range (max 365 days)
    if (end_date - start_date).days > 365:
        raise HTTPException(status_code=400, detail="Date range exceeds 365 days")
    if end_date < start_date:
        raise HTTPException(status_code=400, detail="end_date must be >= start_date")

    # Fetch historical data from DB
    result = await db.execute(
        select(WeatherDaily)
        .where(
            WeatherDaily.field_id == field_id,
            WeatherDaily.date >= start_date,
            WeatherDaily.date <= end_date,
        )
        .order_by(WeatherDaily.date)
    )
    rows = result.scalars().all()
    data = [WeatherDailyOut.model_validate(r) for r in rows]

    # Get centroid for forecast + location
    centroid_result = await db.execute(
        select(
            func.ST_Y(func.ST_Centroid(Field.geom)).label("lat"),
            func.ST_X(func.ST_Centroid(Field.geom)).label("lon"),
        ).where(Field.id == field_id)
    )
    centroid_row = centroid_result.one()
    lat, lon = float(centroid_row.lat), float(centroid_row.lon)

    # Fetch forecast if requested
    forecast: list[WeatherForecastDay] = []
    if include_forecast:
        forecast = await _fetch_forecast(lat, lon, tz_name=farm_tz)

    # Compute summary from DB data
    summary = await _compute_summary(db, field_id, start_date, end_date)

    return WeatherResponse(
        field_id=field_id,
        location=WeatherLocation(latitude=lat, longitude=lon),
        data=data,
        forecast=forecast,
        summary=summary,
    )


@router.get("/fields/{field_id}/weather/summary", response_model=WeatherSummaryOut)
async def get_field_weather_summary(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    days: int = Query(30, ge=1, le=365, description="Number of past days"),
):
    """Quick weather summary for dashboard cards."""
    field = await _get_field_or_404(field_id, ctx.org_id, db)
    farm = await db.get(Farm, field.farm_id)
    farm_tz = _resolve_tz(farm.timezone if farm else None)

    end_date = date.today()
    start_date = end_date - timedelta(days=days)
    return await _compute_summary(db, field_id, start_date, end_date)


@router.post(
    "/fields/{field_id}/weather/backfill",
    response_model=WeatherBackfillResponse,
    status_code=202,
)
async def trigger_weather_backfill(
    field_id: uuid.UUID,
    body: WeatherBackfillRequest,
    ctx: Annotated[OrgContext, Depends(_writer)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Trigger a manual weather backfill for a field."""
    field = await _get_field_or_404(field_id, ctx.org_id, db)
    farm = await db.get(Farm, field.farm_id)
    farm_tz = _resolve_tz(farm.timezone if farm else None)

    if body.days < 1 or body.days > 365:
        raise HTTPException(status_code=400, detail="days must be between 1 and 365")

    from app.tasks.weather import backfill_weather_for_field

    backfill_weather_for_field.delay(str(field_id), days=body.days)

    logger.info(
        "weather_backfill_triggered",
        field_id=str(field_id),
        days=body.days,
        user_id=str(ctx.user.id),
    )
    return WeatherBackfillResponse(
        field_id=field_id,
        status="accepted",
        message=f"Weather backfill for {body.days} days queued.",
    )


async def _compute_summary(
    db: AsyncSession,
    field_id: uuid.UUID,
    start_date: date,
    end_date: date,
) -> WeatherSummaryOut:
    """Compute aggregated weather summary from stored records."""
    result = await db.execute(
        select(
            func.avg(WeatherDaily.temperature_2m_mean).label("avg_temp"),
            func.min(WeatherDaily.temperature_2m_min).label("min_temp"),
            func.max(WeatherDaily.temperature_2m_max).label("max_temp"),
            func.sum(WeatherDaily.precipitation_sum).label("total_precip"),
            func.sum(WeatherDaily.et0_fao_mm).label("total_et0"),
            func.sum(WeatherDaily.gdd_daily).label("gdd_period_sum"),
            func.avg(WeatherDaily.soil_moisture_0_1cm).label("avg_sm_top"),
            func.count()
            .filter(WeatherDaily.temperature_2m_min < 0)
            .label("frost_days"),
            func.count()
            .filter(WeatherDaily.heat_stress_flag.is_(True))
            .label("heat_days"),
            func.max(WeatherDaily.updated_at).label("last_updated"),
        ).where(
            WeatherDaily.field_id == field_id,
            WeatherDaily.date >= start_date,
            WeatherDaily.date <= end_date,
        )
    )
    row = result.one()

    avg_temp = _to_float(row.avg_temp)
    total_precip = _to_float(row.total_precip)
    total_et0 = _to_float(row.total_et0)
    water_deficit = None
    if total_precip is not None and total_et0 is not None:
        water_deficit = round(total_et0 - total_precip, 2)

    # Latest 30-day moisture balance ratio within period (not a multi-year SPEI)
    latest_drought = await db.execute(
        select(WeatherDaily.drought_index)
        .where(
            WeatherDaily.field_id == field_id,
            WeatherDaily.date >= start_date,
            WeatherDaily.date <= end_date,
            WeatherDaily.drought_index.isnot(None),
        )
        .order_by(WeatherDaily.date.desc())
        .limit(1)
    )
    drought_row = latest_drought.scalar()

    gdd_sum = _to_float(row.gdd_period_sum)

    return WeatherSummaryOut(
        field_id=field_id,
        period_start=start_date,
        period_end=end_date,
        avg_temperature=_round_opt(avg_temp, 1),
        min_temperature=_to_float(row.min_temp),
        max_temperature=_to_float(row.max_temp),
        total_precipitation=_round_opt(total_precip, 1),
        total_et0=_round_opt(total_et0, 1),
        water_deficit_mm=water_deficit,
        gdd_cumulative=_round_opt(gdd_sum, 1),
        frost_days=row.frost_days or 0,
        heat_stress_days=row.heat_days or 0,
        avg_soil_moisture_top=_round_opt(_to_float(row.avg_sm_top), 3),
        drought_index=_to_float(drought_row) if drought_row is not None else None,
        drought_index_method="moisture_balance_ratio_30d",
        gdd_base_temp_c=settings.weather_gdd_base_temp,
        last_updated=row.last_updated,
    )


def _to_float(val) -> float | None:
    return float(val) if val is not None else None


def _round_opt(val: float | None, digits: int) -> float | None:
    return round(val, digits) if val is not None else None


# ── Multi-Window Historical Weather (7/14/30/60/90 d) ────────────────


@router.get("/fields/{field_id}/weather/windows", response_model=WeatherWindowsResponse)
async def get_field_weather_windows(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    reference_date: date | None = Query(None, description="Anchor date (defaults to yesterday / last historical day)"),
):
    """Return 7, 14, 30, 60, and 90-day historical reanalysis windows strictly <= reference_date."""
    field = await _get_field_or_404(field_id, ctx.org_id, db)
    farm = await db.get(Farm, field.farm_id)
    farm_tz = _resolve_tz(farm.timezone if farm else None)

    yesterday = date.today() - timedelta(days=1)
    ref_date = min(reference_date, yesterday) if reference_date else yesterday
    win_start = ref_date - timedelta(days=89)

    rows = (
        await db.execute(
            select(WeatherDaily)
            .where(
                WeatherDaily.field_id == field_id,
                WeatherDaily.date >= win_start,
                WeatherDaily.date <= ref_date,
                WeatherDaily.date < date.today(),
            )
            .order_by(WeatherDaily.date.asc())
        )
    ).scalars().all()

    records = [
        {
            "date": r.date,
            "temperature_2m_mean": _to_float(r.temperature_2m_mean),
            "temperature_2m_min": _to_float(r.temperature_2m_min),
            "temperature_2m_max": _to_float(r.temperature_2m_max),
            "precipitation_sum": _to_float(r.precipitation_sum),
            "et0_fao_mm": _to_float(r.et0_fao_mm),
            "shortwave_radiation_sum": _to_float(r.shortwave_radiation_sum),
            "wind_speed_10m_max": _to_float(r.wind_speed_10m_max),
            "relative_humidity_mean": _to_float(r.relative_humidity_mean),
            "vapor_pressure_deficit": _to_float(r.vapor_pressure_deficit),
            "soil_temperature_0cm": _to_float(r.soil_temperature_0cm),
            "soil_temperature_6cm": _to_float(r.soil_temperature_6cm),
            "soil_moisture_0_1cm": _to_float(r.soil_moisture_0_1cm),
            "soil_moisture_3_9cm": _to_float(r.soil_moisture_3_9cm),
            "soil_moisture_27_81cm": _to_float(r.soil_moisture_27_81cm),
            "is_forecast": r.source_dataset == "open_meteo_forecast_nwp" or r.date >= date.today(),
        }
        for r in rows
    ]

    # If DB history has fewer than 60 reanalysis rows or lacks relative_humidity, fetch clean Archive
    has_enough_archive = (
        len([r for r in records if not r["is_forecast"] and r["relative_humidity_mean"] is not None]) >= 60
    )
    if not has_enough_archive:
        centroid_pt = to_shape(field.geom).centroid
        arch = fetch_historical_archive_daily_sync(
            float(centroid_pt.y), float(centroid_pt.x), win_start, ref_date, tz_name=farm_tz
        )
        if arch:
            records = arch

    mw = compute_multi_window_features(records, ref_date, DEFAULT_WEATHER_WINDOWS)
    return WeatherWindowsResponse(
        field_id=str(field_id),
        reference_date=ref_date,
        source=mw["source"],
        source_type=mw["source_type"],
        spatial_resolution_km=mw["spatial_resolution_km"],
        regional_disclaimer=mw["regional_disclaimer"],
        windows=mw["windows"],
        source_specs=WEATHER_SOURCE_SPECS,
    )


# ── Field Projected-UTM Terrain Endpoints ────────────────────────────


async def _compute_and_cache_terrain(db: AsyncSession, field: Field) -> FieldTerrain:
    geom_shape = to_shape(field.geom)
    centroid = geom_shape.centroid
    geom_gj = mapping(geom_shape)
    metrics = extract_terrain_for_geometry_sync(
        float(centroid.y), float(centroid.x), geom_geojson=geom_gj
    )
    if not metrics.get("available"):
        raise HTTPException(
            status_code=503,
            detail=f"Terrain extraction unavailable: {metrics.get('reason', 'unknown error')}",
        )

    vals = {
        "org_id": field.org_id,
        "field_id": field.id,
        "dem_source": metrics["dem_source"],
        "crs_epsg": int(metrics["crs_epsg"]),
        "resolution_m": float(metrics["resolution_m"]),
        "local_context_km": float(metrics["local_context_km"]),
        "elevation_m": metrics["elevation_m"],
        "elevation_median_m": metrics["elevation_median_m"],
        "elevation_min_m": metrics["elevation_min_m"],
        "elevation_max_m": metrics["elevation_max_m"],
        "elevation_stddev_m": metrics["elevation_stddev_m"],
        "relief_m": metrics["relief_m"],
        "slope_deg": metrics["slope_deg"],
        "slope_pct": metrics["slope_pct"],
        "aspect_deg": metrics["aspect_deg"],
        "northness": metrics["northness"],
        "eastness": metrics["eastness"],
        "tri_m": metrics["tri_m"],
        "tpi_150m": metrics["tpi_150m"],
        "tpi_300m": metrics["tpi_300m"],
        "profile_curvature": metrics["profile_curvature"],
        "plan_curvature": metrics["plan_curvature"],
        "mean_curvature": metrics["mean_curvature"],
        "twi_mean": metrics["twi_mean"],
        "landform_class": metrics["landform_class"],
        "drainage_proxy_label": metrics["drainage_proxy_label"],
        "warnings_json": metrics["warnings"],
        "provenance_json": {"source_specs": TERRAIN_SOURCE_SPECS},
        "computed_at": datetime.now(timezone.utc),
    }
    stmt = pg_insert(FieldTerrain).values(**vals)
    stmt = stmt.on_conflict_do_update(
        constraint="uq_field_terrain_field",
        set_={k: stmt.excluded[k] for k in vals if k != "field_id"},
    )
    await db.execute(stmt)
    await db.commit()
    row = (
        await db.execute(select(FieldTerrain).where(FieldTerrain.field_id == field.id))
    ).scalar_one()
    return row


def _terrain_to_out(row: FieldTerrain) -> FieldTerrainOut:
    return FieldTerrainOut(
        field_id=str(row.field_id),
        dem_source=row.dem_source,
        crs_epsg=row.crs_epsg,
        resolution_m=row.resolution_m,
        local_context_km=row.local_context_km,
        elevation_m=row.elevation_m,
        elevation_median_m=row.elevation_median_m,
        elevation_min_m=row.elevation_min_m,
        elevation_max_m=row.elevation_max_m,
        elevation_stddev_m=row.elevation_stddev_m,
        relief_m=row.relief_m,
        slope_deg=row.slope_deg,
        slope_pct=row.slope_pct,
        aspect_deg=row.aspect_deg,
        northness=row.northness,
        eastness=row.eastness,
        tri_m=row.tri_m,
        tpi_150m=row.tpi_150m,
        tpi_300m=row.tpi_300m,
        profile_curvature=row.profile_curvature,
        plan_curvature=row.plan_curvature,
        mean_curvature=row.mean_curvature,
        twi_mean=row.twi_mean,
        landform_class=row.landform_class,
        drainage_proxy_label=row.drainage_proxy_label,
        warnings=list(row.warnings_json or []),
        source_specs=TERRAIN_SOURCE_SPECS,
        computed_at=row.computed_at,
    )


@router.get("/fields/{field_id}/terrain", response_model=FieldTerrainOut)
async def get_field_terrain(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    refresh: bool = Query(False),
):
    """Return projected-UTM Copernicus DEM GLO-30 terrain features for a field."""
    field = await _get_field_or_404(field_id, ctx.org_id, db)
    if not refresh:
        cached = (
            await db.execute(select(FieldTerrain).where(FieldTerrain.field_id == field_id))
        ).scalar_one_or_none()
        if cached:
            return _terrain_to_out(cached)
    row = await _compute_and_cache_terrain(db, field)
    return _terrain_to_out(row)


@router.post("/fields/{field_id}/terrain/refresh", response_model=FieldTerrainOut)
async def refresh_field_terrain(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(_writer)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Idempotently recompute and cache projected-UTM field terrain metrics."""
    field = await _get_field_or_404(field_id, ctx.org_id, db)
    row = await _compute_and_cache_terrain(db, field)
    return _terrain_to_out(row)
