"""Pydantic schemas - farms and fields."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any
from zoneinfo import available_timezones

from pydantic import BaseModel, field_validator, model_validator, Field as PydanticField


_VALID_TIMEZONES = available_timezones()


def normalize_farm_timezone(tz: str | None, country: str | None) -> str | None:
    """Validate an IANA timezone and default/repair Indian farms to Asia/Kolkata."""
    raw_tz = tz.strip() if isinstance(tz, str) else None
    raw_country = country.strip().lower() if isinstance(country, str) else ""
    is_india = raw_country in {"india", "in", "ind"}

    if not raw_tz:
        return "Asia/Kolkata" if is_india else None

    if raw_tz in _VALID_TIMEZONES:
        return raw_tz

    # Handle common shorthand or truncated prefix for Indian farms
    if is_india and raw_tz.lower() in {"asia", "ist", "india", "kolkata", "calcutta"}:
        return "Asia/Kolkata"

    raise ValueError(f"Invalid IANA timezone '{raw_tz}' (e.g. 'Asia/Kolkata')")


# ── Farm ─────────────────────────────────────────────────────────────


class FarmCreate(BaseModel):
    name: str
    country: str | None = None
    region: str | None = None
    timezone: str | None = None

    @model_validator(mode="after")
    def validate_timezone(self) -> "FarmCreate":
        self.timezone = normalize_farm_timezone(self.timezone, self.country)
        return self


class FarmUpdate(BaseModel):
    name: str | None = None
    country: str | None = None
    region: str | None = None
    timezone: str | None = None

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, v: str | None) -> str | None:
        if v is None:
            return None
        raw = v.strip()
        if not raw:
            return None
        if raw not in _VALID_TIMEZONES:
            raise ValueError(f"Invalid IANA timezone '{raw}' (e.g. 'Asia/Kolkata')")
        return raw


class FarmOut(BaseModel):
    id: uuid.UUID
    org_id: uuid.UUID
    name: str
    country: str | None = None
    region: str | None = None
    timezone: str | None = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


# ── Field ────────────────────────────────────────────────────────────


class FieldCreate(BaseModel):
    farm_id: uuid.UUID
    name: str
    geom: dict[str, Any]  # GeoJSON geometry
    crop_type: str | None = None
    season: str | None = None
    tags: list[str] | None = None


class FieldUpdate(BaseModel):
    name: str | None = None
    geom: dict[str, Any] | None = None  # GeoJSON geometry
    crop_type: str | None = None
    season: str | None = None
    tags: list[str] | None = None


class FieldOut(BaseModel):
    id: uuid.UUID
    org_id: uuid.UUID
    farm_id: uuid.UUID
    name: str
    geom: dict[str, Any] | None = None  # GeoJSON geometry
    area_ha: float | None = None
    crop_type: str | None = None
    season: str | None = None
    tags: list[str] | None = PydanticField(default=None, validation_alias="tags_json")
    created_by: uuid.UUID
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True, "populate_by_name": True}

    @field_validator("geom", mode="before")
    @classmethod
    def convert_wkb_to_geojson(cls, v: Any) -> dict[str, Any] | None:
        """Auto-convert GeoAlchemy2 WKBElement to GeoJSON dict."""
        if v is None:
            return None
        if isinstance(v, dict):
            return v
        # WKBElement from GeoAlchemy2
        try:
            from geoalchemy2.shape import to_shape
            from shapely.geometry import mapping

            return mapping(to_shape(v))
        except Exception:
            return None

    @field_validator("tags", mode="before")
    @classmethod
    def normalize_tags(cls, v: Any) -> list[str] | None:
        """Handle tags_json attribute name from ORM."""
        if v is None:
            return None
        return v


class FieldImportResponse(BaseModel):
    imported: int
    errors: list[str] = []


# ── Backfill ─────────────────────────────────────────────────────────


class BackfillIndicesRequest(BaseModel):
    months: int = 24


class BackfillIndicesResponse(BaseModel):
    field_id: uuid.UUID
    status: str
    message: str


class BackfillStatusResponse(BaseModel):
    field_id: uuid.UUID
    has_active_backfill: bool
    pending_jobs: int
    running_jobs: int
    completed_jobs: int
