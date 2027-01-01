"""Authenticated FastAPI router for isolated experimental AI soil predictions (Phase 8 Step 6).

Strictly separated from SoilGrids, WoSIS, SHC, and existing `soil_field_summary`.
Zero external GEE calls, zero fake confidence/intervals, zero `PRODUCTION_APPROVED`.
Gracefully continues operating even when the optional `ai-soil-inference` worker is offline.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Annotated

import redis.asyncio as aioredis
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.core.logging import logger
from app.core.rate_limit import limiter
from app.middleware.auth import OrgContext, get_org_context, require_roles
from app.models.tables import AiSoilPrediction, AiSoilPredictionJob, Field
from app.schemas.ai_soil import (
    AI_SOIL_QUEUE_NAME,
    EXPERIMENTAL_DISCLAIMER,
    MODEL_CATALOG_META,
    AiSoilModelCatalogItem,
    AiSoilModelCatalogResponse,
    AiSoilPredictionCreateRequest,
    AiSoilPredictionJobOut,
    AiSoilPredictionListResponse,
    AiSoilPredictionOut,
)

router = APIRouter()
_writer = require_roles("owner", "admin", "member")
_HEARTBEAT_KEY = f"{AI_SOIL_QUEUE_NAME}:heartbeat"
_CANCEL_PREFIX = f"{AI_SOIL_QUEUE_NAME}:cancel:"


async def _get_field_or_404(field_id: uuid.UUID, org_id: uuid.UUID, db: AsyncSession) -> Field:
    field = await db.get(Field, field_id)
    if not field or field.org_id != org_id or field.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Field not found")
    return field


async def _worker_is_online() -> bool:
    r = None
    try:
        r = aioredis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2)
        return bool(await r.exists(_HEARTBEAT_KEY))
    except Exception:
        return False
    finally:
        if r is not None:
            await r.aclose()


def _job_to_out(
    job: AiSoilPredictionJob,
    preds: list[AiSoilPrediction],
    *,
    worker_online: bool | None = None,
) -> AiSoilPredictionJobOut:
    return AiSoilPredictionJobOut(
        id=job.id,
        field_id=job.field_id,
        idempotency_key=job.idempotency_key,
        model_id=job.model_id,
        input_mode=job.input_mode,
        sampling_mode=job.sampling_mode,
        reference_date=job.reference_date,
        status=job.status,
        cancel_requested=job.cancel_requested,
        attempt_count=job.attempt_count,
        max_attempts=job.max_attempts,
        timeout_s=job.timeout_s,
        worker_id=job.worker_id,
        error_code=job.error_code,
        error_message=job.error_message,
        provenance_json=job.provenance_json,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        updated_at=job.updated_at,
        worker_online_at_enqueue=worker_online,
        predictions=[AiSoilPredictionOut.model_validate(p) for p in preds],
    )


@router.get("/ai-soil/models", response_model=AiSoilModelCatalogResponse)
async def list_ai_soil_models(
    ctx: Annotated[OrgContext, Depends(get_org_context)],
):
    """Return allowlisted frozen AI soil model catalog & Gate 10/15 status."""
    online = await _worker_is_online()
    items = [
        AiSoilModelCatalogItem(model_id=mid, **meta)
        for mid, meta in MODEL_CATALOG_META.items()
    ]
    return AiSoilModelCatalogResponse(worker_online=online, models=items)


@router.post(
    "/fields/{field_id}/ai-soil-predictions",
    response_model=AiSoilPredictionJobOut,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit("10/minute")
async def submit_ai_soil_prediction(
    request: Request,
    field_id: uuid.UUID,
    body: AiSoilPredictionCreateRequest,
    ctx: Annotated[OrgContext, Depends(_writer)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Enqueue an asynchronous experimental AI soil prediction job on `ai_soil_inference`."""
    await _get_field_or_404(field_id, ctx.org_id, db)

    if body.input_mode == "live_gee_blocked":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="GEE_EXTRACTION_AUTHORIZATION_REQUIRED: Fresh external GEE extraction for private fields is disabled pending explicit authorization.",
        )

    # Idempotency check (scoped strictly to org_id!)
    existing_res = await db.execute(
        select(AiSoilPredictionJob).where(
            AiSoilPredictionJob.org_id == ctx.org_id,
            AiSoilPredictionJob.idempotency_key == body.idempotency_key,
        )
    )
    existing = existing_res.scalar_one_or_none()
    if existing is not None:
        if existing.field_id != field_id:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="idempotency_key already bound to a different field in this organization",
            )
        p_res = await db.execute(
            select(AiSoilPrediction)
            .where(AiSoilPrediction.job_id == existing.id, AiSoilPrediction.org_id == ctx.org_id)
            .order_by(AiSoilPrediction.target_variable)
        )
        return _job_to_out(existing, list(p_res.scalars().all()), worker_online=await _worker_is_online())

    job = AiSoilPredictionJob(
        org_id=ctx.org_id,
        field_id=field_id,
        created_by=ctx.user.id,
        idempotency_key=body.idempotency_key,
        model_id=body.model_id,
        input_mode=body.input_mode,
        sampling_mode=body.sampling_mode,
        reference_date=body.reference_date,
        status="pending",
        max_attempts=2,
        timeout_s=body.timeout_s,
        request_params_json={
            "model_id": body.model_id,
            "input_mode": body.input_mode,
            "fixture_index": body.fixture_index,
            "sampling_mode": body.sampling_mode,
            "reference_date": body.reference_date,
            "timeout_s": body.timeout_s,
            "execution_mode": "offline_experimental",
        },
        provenance_json={
            "queue_name": AI_SOIL_QUEUE_NAME,
            "experimental_only": True,
            "production_serving_authorized": False,
            "gate_10_status": "BLOCKED",
            "gate_15_status": "BLOCKED",
            "disclaimer": EXPERIMENTAL_DISCLAIMER,
        },
    )
    db.add(job)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        existing_res = await db.execute(
            select(AiSoilPredictionJob).where(
                AiSoilPredictionJob.org_id == ctx.org_id,
                AiSoilPredictionJob.idempotency_key == body.idempotency_key,
            )
        )
        existing = existing_res.scalar_one_or_none()
        if existing is not None and existing.field_id == field_id:
            return _job_to_out(existing, [], worker_online=await _worker_is_online())
        raise HTTPException(status_code=409, detail="Duplicate idempotency_key conflict")
    await db.refresh(job)

    # Enqueue strict allowlist JSON job envelope onto dedicated Redis queue `ai_soil_inference`
    # Never includes raw GPS, JWTs, secrets, or filesystem paths!
    payload = {
        "contract_version": "8.6.0-v1",
        "job_id": str(job.id),
        "org_id": str(ctx.org_id),
        "field_id": str(field_id),
        "model_id": body.model_id,
        "input_mode": body.input_mode,
        "fixture_index": body.fixture_index,
        "sampling_mode": body.sampling_mode,
        "reference_date": body.reference_date,
        "timeout_s": body.timeout_s,
        "execution_mode": "offline_experimental",
        "experimental_authorized": True,
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    online = False
    r = None
    try:
        r = aioredis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2)
        online = bool(await r.exists(_HEARTBEAT_KEY))
        await r.rpush(AI_SOIL_QUEUE_NAME, json.dumps(payload, allow_nan=False))
        logger.info("ai_soil_job_enqueued", job_id=str(job.id), model_id=body.model_id, worker_online=online)
    except Exception:
        job.error_code = "QUEUE_UNAVAILABLE"
        job.error_message = "Dedicated AI inference queue temporarily unavailable; existing OpenFarm services remain unaffected."
        job.status = "failed"
        await db.commit()
        await db.refresh(job)
        logger.error("ai_soil_job_enqueue_failed", job_id=str(job.id))
    finally:
        if r is not None:
            await r.aclose()

    return _job_to_out(job, [], worker_online=online)


@router.get("/fields/{field_id}/ai-soil-predictions", response_model=AiSoilPredictionListResponse)
async def list_field_ai_soil_predictions(
    field_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: int = Query(default=25, ge=1, le=100),
):
    """List isolated experimental AI soil jobs & predictions for an authorized field."""
    await _get_field_or_404(field_id, ctx.org_id, db)

    j_res = await db.execute(
        select(AiSoilPredictionJob)
        .where(AiSoilPredictionJob.field_id == field_id, AiSoilPredictionJob.org_id == ctx.org_id)
        .order_by(AiSoilPredictionJob.created_at.desc())
        .limit(limit)
    )
    jobs = list(j_res.scalars().all())
    p_res = await db.execute(
        select(AiSoilPrediction)
        .where(AiSoilPrediction.field_id == field_id, AiSoilPrediction.org_id == ctx.org_id)
        .order_by(AiSoilPrediction.created_at.desc())
        .limit(limit * 2)
    )
    preds = list(p_res.scalars().all())
    preds_by_job: dict[uuid.UUID, list[AiSoilPrediction]] = {}
    for p in preds:
        preds_by_job.setdefault(p.job_id, []).append(p)

    return AiSoilPredictionListResponse(
        field_id=field_id,
        jobs=[_job_to_out(j, preds_by_job.get(j.id, [])) for j in jobs],
        predictions=[AiSoilPredictionOut.model_validate(p) for p in preds],
    )


@router.get("/fields/{field_id}/ai-soil-predictions/{prediction_id}", response_model=AiSoilPredictionOut)
async def get_field_ai_soil_prediction(
    field_id: uuid.UUID,
    prediction_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Retrieve one isolated AI soil prediction record strictly scoped to org + field."""
    await _get_field_or_404(field_id, ctx.org_id, db)
    res = await db.execute(
        select(AiSoilPrediction).where(
            AiSoilPrediction.id == prediction_id,
            AiSoilPrediction.field_id == field_id,
            AiSoilPrediction.org_id == ctx.org_id,
        )
    )
    pred = res.scalar_one_or_none()
    if pred is None:
        raise HTTPException(status_code=404, detail="AI soil prediction not found")
    return AiSoilPredictionOut.model_validate(pred)


@router.get("/fields/{field_id}/ai-soil-prediction-jobs/{job_id}", response_model=AiSoilPredictionJobOut)
async def get_field_ai_soil_job(
    field_id: uuid.UUID,
    job_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(get_org_context)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Retrieve status and results of an asynchronous AI soil prediction job."""
    await _get_field_or_404(field_id, ctx.org_id, db)
    res = await db.execute(
        select(AiSoilPredictionJob).where(
            AiSoilPredictionJob.id == job_id,
            AiSoilPredictionJob.field_id == field_id,
            AiSoilPredictionJob.org_id == ctx.org_id,
        )
    )
    job = res.scalar_one_or_none()
    if job is None:
        raise HTTPException(status_code=404, detail="AI soil prediction job not found")
    p_res = await db.execute(
        select(AiSoilPrediction)
        .where(AiSoilPrediction.job_id == job.id, AiSoilPrediction.org_id == ctx.org_id)
        .order_by(AiSoilPrediction.target_variable)
    )
    return _job_to_out(job, list(p_res.scalars().all()), worker_online=await _worker_is_online())


@router.post("/fields/{field_id}/ai-soil-prediction-jobs/{job_id}/cancel", response_model=AiSoilPredictionJobOut)
async def cancel_field_ai_soil_job(
    field_id: uuid.UUID,
    job_id: uuid.UUID,
    ctx: Annotated[OrgContext, Depends(_writer)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Request cooperative cancellation of a pending/running AI soil prediction job."""
    await _get_field_or_404(field_id, ctx.org_id, db)
    res = await db.execute(
        select(AiSoilPredictionJob).where(
            AiSoilPredictionJob.id == job_id,
            AiSoilPredictionJob.field_id == field_id,
            AiSoilPredictionJob.org_id == ctx.org_id,
        )
    )
    job = res.scalar_one_or_none()
    if job is None:
        raise HTTPException(status_code=404, detail="AI soil prediction job not found")

    if job.status in {"succeeded", "completed_withheld", "failed", "cancelled", "timed_out"}:
        return _job_to_out(job, [])

    job.cancel_requested = True
    if job.status == "pending":
        job.status = "cancelled"
        job.completed_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(job)

    r = None
    try:
        r = aioredis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2)
        await r.setex(f"{_CANCEL_PREFIX}{job.id}", 3600, "1")
    except Exception:
        pass
    finally:
        if r is not None:
            await r.aclose()

    return _job_to_out(job, [])
