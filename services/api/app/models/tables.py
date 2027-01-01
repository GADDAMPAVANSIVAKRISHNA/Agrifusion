"""SQLAlchemy ORM models - mirrors 0001_initial_schema.py."""

from __future__ import annotations

import uuid
from datetime import date as _date, datetime

from geoalchemy2 import Geometry
from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


# ── Auth / RBAC ──────────────────────────────────────────────────────


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    avatar_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    memberships: Mapped[list[OrgMember]] = relationship(
        back_populates="user", lazy="selectin"
    )


class Org(Base):
    __tablename__ = "orgs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    members: Mapped[list[OrgMember]] = relationship(
        back_populates="org", lazy="selectin"
    )


class OrgMember(Base):
    __tablename__ = "org_members"
    __table_args__ = (UniqueConstraint("org_id", "user_id", name="uq_org_member"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="member")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    org: Mapped[Org] = relationship(back_populates="members")
    user: Mapped[User] = relationship(back_populates="memberships")


class Invite(Base):
    __tablename__ = "invites"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    email: Mapped[str] = mapped_column(String(320), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="member")
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    invited_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    accepted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


# ── Farms / Fields ───────────────────────────────────────────────────


class Farm(Base):
    __tablename__ = "farms"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    country: Mapped[str | None] = mapped_column(String(3), nullable=True)
    region: Mapped[str | None] = mapped_column(String(255), nullable=True)
    timezone: Mapped[str | None] = mapped_column(String(50), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    fields: Mapped[list[Field]] = relationship(back_populates="farm", lazy="selectin")


class Field(Base):
    __tablename__ = "fields"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    farm_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("farms.id"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    geom = mapped_column(Geometry("MULTIPOLYGON", srid=4326), nullable=False)
    area_ha: Mapped[float | None] = mapped_column(Numeric(12, 4), nullable=True)
    crop_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    season: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags_json = mapped_column(JSONB, nullable=True)
    created_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    farm: Mapped[Farm] = relationship(back_populates="fields")


# ── Observations / Layers ────────────────────────────────────────────


class RasterLayer(Base):
    __tablename__ = "raster_layers"
    __table_args__ = (
        UniqueConstraint(
            "field_id", "date", "layer_type", name="uq_raster_field_date_type"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("fields.id"), nullable=False
    )
    layer_type: Mapped[str] = mapped_column(Text, nullable=False, default="NDVI")
    satellite: Mapped[str] = mapped_column(Text, nullable=False, default="S2")
    date: Mapped[_date] = mapped_column(Date, nullable=False)
    cog_uri: Mapped[str] = mapped_column(Text, nullable=False)
    min: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    max: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    params_json = mapped_column(JSONB, nullable=True)
    provenance_json = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class FieldStat(Base):
    __tablename__ = "field_stats"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("fields.id"), nullable=False, index=True
    )
    layer_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("raster_layers.id"), nullable=False, index=True
    )
    date: Mapped[_date] = mapped_column(Date, nullable=False)
    mean: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    median: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    min: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    max: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    p10: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    p90: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    stddev: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    quality_score: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ── Alerts / Scouting ────────────────────────────────────────────────


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("fields.id"), nullable=False, index=True
    )
    date: Mapped[_date] = mapped_column(Date, nullable=False)
    severity: Mapped[str] = mapped_column(String(20), nullable=False)
    rule_name: Mapped[str] = mapped_column(String(50), nullable=False)
    rule_params_json = mapped_column(JSONB, nullable=True)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="open")
    index_type: Mapped[str | None] = mapped_column(
        String(20), nullable=True, default="ndvi"
    )
    weather_context = mapped_column(JSONB, nullable=True)
    soil_context = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ScoutingObservation(Base):
    __tablename__ = "scouting_observations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("fields.id"), nullable=False, index=True
    )
    alert_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("alerts.id"), nullable=True
    )
    geom_point = mapped_column(Geometry("POINT", srid=4326), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags_json = mapped_column(JSONB, nullable=True)
    photo_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    weather_snapshot = mapped_column(JSONB, nullable=True)
    created_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ── Jobs / Audit / Share ─────────────────────────────────────────────


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("fields.id"), nullable=True, index=True
    )
    type: Mapped[str] = mapped_column(String(50), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    progress_json = mapped_column(JSONB, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    params_json = mapped_column(JSONB, nullable=True)
    created_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    metadata_json = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ShareLink(Base):
    __tablename__ = "share_links"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("fields.id"), nullable=False
    )
    token: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    scope: Mapped[str] = mapped_column(String(50), nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    revoked_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=True
    )
    created_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ── Boundary Detection ───────────────────────────────────────────────


class DetectedBoundary(Base):
    __tablename__ = "detected_boundaries"
    __table_args__ = (
        Index("ix_detected_boundaries_org_id", "org_id"),
        Index("ix_detected_boundaries_job_id", "job_id"),
        Index("ix_detected_boundaries_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    job_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("jobs.id"), nullable=False
    )
    geom = mapped_column(Geometry("MULTIPOLYGON", srid=4326), nullable=False)
    area_ha: Mapped[float | None] = mapped_column(Numeric(12, 4), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, server_default="pending"
    )
    accepted_field_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("fields.id"), nullable=True
    )
    detection_date: Mapped[_date | None] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


# ── Weather Data ─────────────────────────────────────────────────────


class WeatherDaily(Base):
    __tablename__ = "weather_daily"
    __table_args__ = (
        UniqueConstraint("field_id", "date", name="uq_weather_field_date"),
        Index("idx_weather_field_date", "field_id", "date"),
        Index("idx_weather_org_id", "org_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("fields.id", ondelete="CASCADE"),
        nullable=False,
    )
    date: Mapped[_date] = mapped_column(Date, nullable=False)
    latitude: Mapped[float] = mapped_column(Numeric(10, 8), nullable=False)
    longitude: Mapped[float] = mapped_column(Numeric(11, 8), nullable=False)

    # Raw Open-Meteo variables
    temperature_2m_min: Mapped[float | None] = mapped_column(Numeric(5, 2))
    temperature_2m_max: Mapped[float | None] = mapped_column(Numeric(5, 2))
    temperature_2m_mean: Mapped[float | None] = mapped_column(Numeric(5, 2))
    precipitation_sum: Mapped[float | None] = mapped_column(Numeric(6, 2))
    et0_fao_mm: Mapped[float | None] = mapped_column(Numeric(6, 2))
    soil_temperature_0cm: Mapped[float | None] = mapped_column(Numeric(5, 2))
    soil_temperature_6cm: Mapped[float | None] = mapped_column(Numeric(5, 2))
    soil_temperature_18cm: Mapped[float | None] = mapped_column(Numeric(5, 2))
    soil_temperature_54cm: Mapped[float | None] = mapped_column(Numeric(5, 2))
    soil_moisture_0_1cm: Mapped[float | None] = mapped_column(Numeric(5, 3))
    soil_moisture_1_3cm: Mapped[float | None] = mapped_column(Numeric(5, 3))
    soil_moisture_3_9cm: Mapped[float | None] = mapped_column(Numeric(5, 3))
    soil_moisture_9_27cm: Mapped[float | None] = mapped_column(Numeric(5, 3))
    soil_moisture_27_81cm: Mapped[float | None] = mapped_column(Numeric(5, 3))
    vapor_pressure_deficit: Mapped[float | None] = mapped_column(Numeric(5, 2))
    shortwave_radiation_sum: Mapped[float | None] = mapped_column(Numeric(7, 2))
    wind_speed_10m_max: Mapped[float | None] = mapped_column(Numeric(5, 2))
    cloud_cover_mean: Mapped[int | None] = mapped_column(Integer, nullable=True)
    relative_humidity_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    source_dataset: Mapped[str | None] = mapped_column(String(50), nullable=True)

    # Derived agricultural indices
    gdd_daily: Mapped[float | None] = mapped_column(Numeric(5, 1))
    gdd_cumulative: Mapped[float | None] = mapped_column(Numeric(8, 1))
    water_balance_30d_mm: Mapped[float | None] = mapped_column(Numeric(7, 2))
    drought_index: Mapped[float | None] = mapped_column(Numeric(5, 2))
    heat_stress_flag: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    # Metadata
    source: Mapped[str | None] = mapped_column(Text, server_default="open-meteo")
    model_used: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ── Soil Data ────────────────────────────────────────────────────────


class SoilProfile(Base):
    __tablename__ = "soil_profiles"
    __table_args__ = (
        Index("idx_soil_profiles_field_id", "field_id"),
        Index("idx_soil_profiles_org_id", "org_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("fields.id", ondelete="CASCADE"),
        nullable=False,
    )
    source: Mapped[str] = mapped_column(
        String(20), nullable=False
    )  # soilgrids | polaris
    source_resolution_m: Mapped[int | None] = mapped_column(Integer)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    metadata_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    layers = relationship(
        "SoilLayer", back_populates="profile", cascade="all, delete-orphan"
    )


class SoilLayer(Base):
    __tablename__ = "soil_layers"
    __table_args__ = (
        UniqueConstraint(
            "profile_id", "depth_top_cm", name="uq_soil_layer_profile_depth"
        ),
        Index("idx_soil_layers_profile_id", "profile_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    profile_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("soil_profiles.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Depth range (GlobalSoilMap standard: 0-5, 5-15, 15-30, 30-60, 60-100, 100-200 cm)
    depth_top_cm: Mapped[int] = mapped_column(Integer, nullable=False)
    depth_bottom_cm: Mapped[int] = mapped_column(Integer, nullable=False)

    # Baseline properties
    sand_pct: Mapped[float | None] = mapped_column(Float)
    silt_pct: Mapped[float | None] = mapped_column(Float)
    clay_pct: Mapped[float | None] = mapped_column(Float)
    ph: Mapped[float | None] = mapped_column(Float)
    soc_g_kg: Mapped[float | None] = mapped_column(Float)  # soil organic carbon
    bd_kg_dm3: Mapped[float | None] = mapped_column(Float)  # bulk density
    cec_cmol_kg: Mapped[float | None] = mapped_column(Float)  # cation exchange capacity
    nitrogen_g_kg: Mapped[float | None] = mapped_column(Float)
    cfvo_pct: Mapped[float | None] = mapped_column(Float)  # coarse fragments vol %

    # Water retention
    fc_vol_pct: Mapped[float | None] = mapped_column(
        Float
    )  # field capacity (θ at 33kPa)
    wp_vol_pct: Mapped[float | None] = mapped_column(
        Float
    )  # wilting point (θ at 1500kPa)
    awc_mm: Mapped[float | None] = mapped_column(
        Float
    )  # available water capacity for layer
    ksat_cm_day: Mapped[float | None] = mapped_column(
        Float
    )  # saturated hydraulic conductivity

    # Texture classification
    texture_class: Mapped[str | None] = mapped_column(String(20))

    # Uncertainty (90% confidence intervals)
    sand_q05: Mapped[float | None] = mapped_column(Float)
    sand_q95: Mapped[float | None] = mapped_column(Float)
    clay_q05: Mapped[float | None] = mapped_column(Float)
    clay_q95: Mapped[float | None] = mapped_column(Float)
    ph_q05: Mapped[float | None] = mapped_column(Float)
    ph_q95: Mapped[float | None] = mapped_column(Float)
    soc_q05: Mapped[float | None] = mapped_column(Float)
    soc_q95: Mapped[float | None] = mapped_column(Float)
    ksat_q05: Mapped[float | None] = mapped_column(Float)
    ksat_q95: Mapped[float | None] = mapped_column(Float)

    profile = relationship("SoilProfile", back_populates="layers")


class SoilFieldSummary(Base):
    __tablename__ = "soil_field_summary"
    __table_args__ = (UniqueConstraint("field_id", name="uq_soil_field_summary_field"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("fields.id", ondelete="CASCADE"),
        nullable=False,
    )
    profile_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("soil_profiles.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Aggregated properties
    dominant_texture: Mapped[str | None] = mapped_column(String(20))
    avg_ph: Mapped[float | None] = mapped_column(Float)
    total_soc_stock_t_ha: Mapped[float | None] = mapped_column(Float)
    rootzone_awc_mm: Mapped[float | None] = mapped_column(Float)  # 0-100cm integrated
    drainage_class: Mapped[str | None] = mapped_column(String(30))

    # Risk scores (0–1 scale)
    acidification_risk: Mapped[float | None] = mapped_column(Float)
    compaction_risk: Mapped[float | None] = mapped_column(Float)
    leaching_risk: Mapped[float | None] = mapped_column(Float)
    rooting_constraint: Mapped[float | None] = mapped_column(Float)
    waterlogging_risk: Mapped[float | None] = mapped_column(Float)

    # Carbon
    topsoil_soc_stock_t_ha: Mapped[float | None] = mapped_column(Float)  # 0-30cm

    # Data quality
    data_quality_score: Mapped[float | None] = mapped_column(
        Float
    )  # 0–1, higher=better

    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ── ISRIC WoSIS India Measured Reference Data ────────────────────────


class WosisSite(Base):
    __tablename__ = "wosis_sites"
    __table_args__ = (
        Index("idx_wosis_sites_uncertain", "is_location_uncertain"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    wosis_site_id: Mapped[int] = mapped_column(Integer, unique=True, nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    geom: Mapped[object] = mapped_column(
        Geometry("POINT", srid=4326, spatial_index=False), nullable=False
    )
    positional_uncertainty_label: Mapped[str] = mapped_column(
        String(40), nullable=False
    )
    uncertainty_min_m: Mapped[int | None] = mapped_column(Integer, nullable=True)
    uncertainty_max_m: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_location_uncertain: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True
    )
    country_name: Mapped[str] = mapped_column(
        String(60), nullable=False, default="India"
    )
    region: Mapped[str | None] = mapped_column(String(80), nullable=True)
    continent: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    profiles = relationship(
        "WosisProfile", back_populates="site", cascade="all, delete-orphan"
    )


class WosisProfile(Base):
    __tablename__ = "wosis_profiles"
    __table_args__ = (
        Index("idx_wosis_profiles_site", "wosis_site_id"),
        Index("idx_wosis_profiles_dataset", "dataset_code"),
        Index("idx_wosis_profiles_uncertain", "is_location_uncertain"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    wosis_profile_id: Mapped[int] = mapped_column(Integer, unique=True, nullable=False)
    profile_code: Mapped[str | None] = mapped_column(String(80), nullable=True)
    site_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("wosis_sites.id", ondelete="CASCADE"),
        nullable=False,
    )
    wosis_site_id: Mapped[int] = mapped_column(Integer, nullable=False)
    dataset_code: Mapped[str] = mapped_column(String(50), nullable=False)
    sampling_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sampling_month: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sampling_day: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sampling_date_str: Mapped[str | None] = mapped_column(String(20), nullable=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    geom: Mapped[object] = mapped_column(
        Geometry("POINT", srid=4326, spatial_index=False), nullable=False
    )
    positional_uncertainty_label: Mapped[str] = mapped_column(
        String(40), nullable=False
    )
    is_location_uncertain: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True
    )
    wrb_reference_soil_group: Mapped[str | None] = mapped_column(
        String(80), nullable=True
    )
    wrb_publication_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fao_major_group: Mapped[str | None] = mapped_column(String(80), nullable=True)
    fao_soil_unit: Mapped[str | None] = mapped_column(String(80), nullable=True)
    usda_order_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    usda_suborder: Mapped[str | None] = mapped_column(String(80), nullable=True)
    usda_great_group: Mapped[str | None] = mapped_column(String(80), nullable=True)
    usda_subgroup: Mapped[str | None] = mapped_column(String(120), nullable=True)
    primary_licence: Mapped[str | None] = mapped_column(String(200), nullable=True)
    metadata_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    site = relationship("WosisSite", back_populates="profiles")
    observations = relationship(
        "WosisObservation",
        back_populates="profile",
        cascade="all, delete-orphan",
    )


class WosisObservation(Base):
    __tablename__ = "wosis_observations"
    __table_args__ = (
        UniqueConstraint(
            "wosis_layer_id", "property_code", name="uq_wosis_obs_layer_prop"
        ),
        Index("idx_wosis_obs_profile", "wosis_profile_id"),
        Index("idx_wosis_obs_prop", "property_code"),
        Index("idx_wosis_obs_group", "property_group"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    wosis_profile_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("wosis_profiles.wosis_profile_id", ondelete="CASCADE"),
        nullable=False,
    )
    wosis_layer_id: Mapped[int] = mapped_column(Integer, nullable=False)
    layer_name: Mapped[str | None] = mapped_column(String(40), nullable=True)
    upper_depth_cm: Mapped[float] = mapped_column(Float, nullable=False)
    lower_depth_cm: Mapped[float] = mapped_column(Float, nullable=False)
    organic_surface: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    property_code: Mapped[str] = mapped_column(String(30), nullable=False)
    property_group: Mapped[str] = mapped_column(String(40), nullable=False)
    value_avg: Mapped[float] = mapped_column(Float, nullable=False)
    raw_values_json: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    replicate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    unit: Mapped[str] = mapped_column(String(20), nullable=False)
    method_summary: Mapped[str] = mapped_column(String(255), nullable=False)
    method_options_raw: Mapped[str | None] = mapped_column(Text, nullable=True)
    dataset_id: Mapped[str] = mapped_column(String(50), nullable=False)
    observation_date_str: Mapped[str | None] = mapped_column(String(20), nullable=True)
    licence: Mapped[str | None] = mapped_column(String(200), nullable=True)
    source_file: Mapped[str] = mapped_column(String(120), nullable=False)

    profile = relationship("WosisProfile", back_populates="observations")


class WosisMlHorizon(Base):
    __tablename__ = "wosis_ml_horizons"
    __table_args__ = (
        Index("idx_wosis_ml_profile", "wosis_profile_id"),
        Index("idx_wosis_ml_spatial_eligible", "ml_spatial_eligible"),
        Index("idx_wosis_ml_depth", "upper_depth_cm", "lower_depth_cm"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    wosis_layer_id: Mapped[int] = mapped_column(Integer, unique=True, nullable=False)
    wosis_profile_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("wosis_profiles.wosis_profile_id", ondelete="CASCADE"),
        nullable=False,
    )
    wosis_site_id: Mapped[int] = mapped_column(Integer, nullable=False)
    profile_code: Mapped[str | None] = mapped_column(String(80), nullable=True)
    dataset_code: Mapped[str] = mapped_column(String(50), nullable=False)
    layer_name: Mapped[str | None] = mapped_column(String(40), nullable=True)
    upper_depth_cm: Mapped[float] = mapped_column(Float, nullable=False)
    lower_depth_cm: Mapped[float] = mapped_column(Float, nullable=False)
    midpoint_depth_cm: Mapped[float] = mapped_column(Float, nullable=False)
    thickness_cm: Mapped[float] = mapped_column(Float, nullable=False)
    organic_surface: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    geom: Mapped[object] = mapped_column(
        Geometry("POINT", srid=4326, spatial_index=False), nullable=False
    )
    positional_uncertainty_label: Mapped[str] = mapped_column(
        String(40), nullable=False
    )
    is_location_uncertain: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True
    )
    ml_spatial_eligible: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    sampling_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sampling_date_str: Mapped[str | None] = mapped_column(String(20), nullable=True)
    wrb_reference_soil_group: Mapped[str | None] = mapped_column(
        String(80), nullable=True
    )
    usda_order_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    primary_licence: Mapped[str | None] = mapped_column(String(200), nullable=True)

    # Measured properties — strictly NULL when unmeasured (never 0-imputed)
    ph_h2o: Mapped[float | None] = mapped_column(Float, nullable=True)
    ph_h2o_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    ph_cacl2: Mapped[float | None] = mapped_column(Float, nullable=True)
    ph_cacl2_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    ph_kcl: Mapped[float | None] = mapped_column(Float, nullable=True)
    ph_kcl_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    soc_g_kg: Mapped[float | None] = mapped_column(Float, nullable=True)
    soc_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    nitrogen_g_kg: Mapped[float | None] = mapped_column(Float, nullable=True)
    nitrogen_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    phosphorus_retention_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    caco3_g_kg: Mapped[float | None] = mapped_column(Float, nullable=True)
    caco3_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    cec_cmol_kg: Mapped[float | None] = mapped_column(Float, nullable=True)
    cec_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    ecec_cmol_kg: Mapped[float | None] = mapped_column(Float, nullable=True)
    ec_1_2_ds_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    ec_1_2_5_ds_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    ec_sat_paste_ds_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    clay_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    silt_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    sand_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    texture_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    texture_class_usda: Mapped[str | None] = mapped_column(String(30), nullable=True)
    texture_sum_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    texture_closure_ok: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    bd_fine_oven_dry_kg_dm3: Mapped[float | None] = mapped_column(Float, nullable=True)
    bd_fine_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    bd_fine_33kpa_kg_dm3: Mapped[float | None] = mapped_column(Float, nullable=True)
    bd_whole_oven_dry_kg_dm3: Mapped[float | None] = mapped_column(Float, nullable=True)
    wc_33kpa_vol_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    wc_1500kpa_vol_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    water_ret_vol_method: Mapped[str | None] = mapped_column(String(255), nullable=True)
    awc_measured_vol_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    wc_33kpa_grav_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    wc_1500kpa_grav_pct: Mapped[float | None] = mapped_column(Float, nullable=True)

    # AI/ML missingness & eligibility flags
    has_ph: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_soc: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_nitrogen: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_texture: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_water_retention: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    measured_property_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    available_properties_json: Mapped[list | None] = mapped_column(JSONB, nullable=True)


# ── India Soil Health Card (SHC) Reference Data ─────────────────────


class ShcSample(Base):
    """Point-level Soil Health Card observations from Bharat Atlas / SLUSI (CC0-1.0)."""

    __tablename__ = "shc_samples"
    __table_args__ = (
        Index("idx_shc_samples_state_dist", "state_code", "district_code"),
        Index("idx_shc_samples_cycle", "cycle"),
        Index("idx_shc_samples_ml_eligible", "ml_base_eligible"),
    )

    slusi_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    computed_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    cycle: Mapped[str] = mapped_column(String(16), nullable=False)
    sample_date: Mapped[_date | None] = mapped_column(Date, nullable=True)
    state_code: Mapped[str] = mapped_column(String(10), nullable=False)
    state_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    district_code: Mapped[str] = mapped_column(String(10), nullable=False)
    district_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    subdistrict_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    village_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    survey_no: Mapped[str | None] = mapped_column(String(80), nullable=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    geom: Mapped[object] = mapped_column(
        Geometry("POINT", srid=4326, spatial_index=False), nullable=False
    )

    # Cleaned nutrients (NULL when missing, 0-placeholder, or out of physical bounds)
    n_kg_ha: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_kg_ha: Mapped[float | None] = mapped_column(Float, nullable=True)
    k_kg_ha: Mapped[float | None] = mapped_column(Float, nullable=True)
    oc_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    ph: Mapped[float | None] = mapped_column(Float, nullable=True)
    ec_ds_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    s_ppm: Mapped[float | None] = mapped_column(Float, nullable=True)
    zn_ppm: Mapped[float | None] = mapped_column(Float, nullable=True)
    fe_ppm: Mapped[float | None] = mapped_column(Float, nullable=True)
    cu_ppm: Mapped[float | None] = mapped_column(Float, nullable=True)
    mn_ppm: Mapped[float | None] = mapped_column(Float, nullable=True)
    b_ppm: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Raw outlier provenance & AI/ML readiness
    outlier_flags_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    outlier_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ml_base_eligible: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    pk_ml_advisory: Mapped[str] = mapped_column(
        String(50), nullable=False, default="auxiliary_management_sensitive"
    )
    source: Mapped[str] = mapped_column(
        String(40), nullable=False, default="slusi_bharatlas"
    )
    licence: Mapped[str] = mapped_column(String(40), nullable=False, default="CC0-1.0")


class ShcVillageAggregate(Base):
    """Village-level SHC nutrient status counts from official DAC portal extract (NO fake GPS)."""

    __tablename__ = "shc_village_aggregates"
    __table_args__ = (
        UniqueConstraint(
            "year",
            "state_code",
            "district_code",
            "block_code",
            "village_code",
            name="uq_shc_village_year",
        ),
        Index("idx_shc_village_state_dist", "state_code", "district_code"),
        Index("idx_shc_village_name", "village_name"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    year: Mapped[str] = mapped_column(String(16), nullable=False)
    state_code: Mapped[str] = mapped_column(String(10), nullable=False)
    state_name: Mapped[str] = mapped_column(String(80), nullable=False)
    district_code: Mapped[str] = mapped_column(String(10), nullable=False)
    district_name: Mapped[str] = mapped_column(String(100), nullable=False)
    block_code: Mapped[str] = mapped_column(String(16), nullable=False)
    block_name: Mapped[str] = mapped_column(String(100), nullable=False)
    village_code: Mapped[str] = mapped_column(String(20), nullable=False)
    village_name: Mapped[str] = mapped_column(String(120), nullable=False)
    spatial_granularity: Mapped[str] = mapped_column(
        String(30), nullable=False, default="village_aggregate"
    )
    has_gps: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    n_high: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_medium: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_low: Mapped[int | None] = mapped_column(Integer, nullable=True)
    p_high: Mapped[int | None] = mapped_column(Integer, nullable=True)
    p_medium: Mapped[int | None] = mapped_column(Integer, nullable=True)
    p_low: Mapped[int | None] = mapped_column(Integer, nullable=True)
    k_high: Mapped[int | None] = mapped_column(Integer, nullable=True)
    k_medium: Mapped[int | None] = mapped_column(Integer, nullable=True)
    k_low: Mapped[int | None] = mapped_column(Integer, nullable=True)
    oc_high: Mapped[int | None] = mapped_column(Integer, nullable=True)
    oc_medium: Mapped[int | None] = mapped_column(Integer, nullable=True)
    oc_low: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ph_acidic: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ph_neutral: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ph_alkaline: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ec_non_saline: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ec_saline: Mapped[int | None] = mapped_column(Integer, nullable=True)
    s_sufficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    s_deficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    zn_sufficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    zn_deficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fe_sufficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fe_deficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cu_sufficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cu_deficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mn_sufficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mn_deficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    b_sufficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    b_deficient: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_macro_samples: Mapped[int | None] = mapped_column(Integer, nullable=True)

    source: Mapped[str] = mapped_column(
        String(80), nullable=False, default="dac_shc_village_analysis"
    )
    licence: Mapped[str] = mapped_column(
        String(80),
        nullable=False,
        default="NDSAP / Gov. of India Open Data (soilhealth.dac.gov.in)",
    )


class ShcDistrictSummary(Base):
    """Pre-aggregated district summary combining SLUSI medians & village status totals."""

    __tablename__ = "shc_district_summaries"
    __table_args__ = (
        UniqueConstraint(
            "state_code", "district_code", "cycle", name="uq_shc_district_cycle"
        ),
        Index("idx_shc_dist_state", "state_code"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    state_code: Mapped[str] = mapped_column(String(10), nullable=False)
    state_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    district_code: Mapped[str] = mapped_column(String(10), nullable=False)
    district_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    cycle: Mapped[str] = mapped_column(String(16), nullable=False)
    slusi_sample_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ml_eligible_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    village_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    village_macro_tests: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    medians_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)


# ── Sentinel-1 SAR Observations ─────────────────────────────────────


class SarObservation(Base):
    """Field-level Sentinel-1 GRD/RTC radar observation with strict orbit separation."""

    __tablename__ = "sar_observations"
    __table_args__ = (
        UniqueConstraint(
            "field_id",
            "acquisition_date",
            "orbit_state",
            "relative_orbit",
            name="uq_sar_field_date_orbit",
        ),
        Index("idx_sar_obs_field_date", "field_id", "acquisition_date"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("fields.id", ondelete="CASCADE"),
        nullable=False,
    )
    scene_id: Mapped[str] = mapped_column(String(120), nullable=False)
    acquisition_date: Mapped[_date] = mapped_column(Date, nullable=False)
    acquisition_datetime: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    platform: Mapped[str | None] = mapped_column(String(30), nullable=True)
    instrument_mode: Mapped[str] = mapped_column(String(10), nullable=False, default="IW")
    orbit_state: Mapped[str] = mapped_column(String(20), nullable=False)
    relative_orbit: Mapped[int | None] = mapped_column(Integer, nullable=True)
    absolute_orbit: Mapped[int | None] = mapped_column(Integer, nullable=True)
    incidence_angle_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    spatial_resolution_m: Mapped[float] = mapped_column(Float, nullable=False, default=10.0)
    polarizations: Mapped[str] = mapped_column(String(20), nullable=False, default="VV,VH")

    # Backscatter (linear power and decibel, speckle-filtered in linear power)
    vv_linear_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    vh_linear_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    vv_db_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    vv_db_median: Mapped[float | None] = mapped_column(Float, nullable=True)
    vv_db_stddev: Mapped[float | None] = mapped_column(Float, nullable=True)
    vh_db_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    vh_db_median: Mapped[float | None] = mapped_column(Float, nullable=True)
    vh_db_stddev: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Polarimetric ratios & Dual-Pol RVI (computed strictly in linear power domain)
    vv_vh_ratio_linear: Mapped[float | None] = mapped_column(Float, nullable=True)
    vh_vv_ratio_linear: Mapped[float | None] = mapped_column(Float, nullable=True)
    vv_vh_diff_db: Mapped[float | None] = mapped_column(Float, nullable=True)
    rvi_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    rvi_median: Mapped[float | None] = mapped_column(Float, nullable=True)
    rvi_p10: Mapped[float | None] = mapped_column(Float, nullable=True)
    rvi_p90: Mapped[float | None] = mapped_column(Float, nullable=True)
    rvi_stddev: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Same-orbit temporal change metrics
    delta_vv_db: Mapped[float | None] = mapped_column(Float, nullable=True)
    delta_vh_db: Mapped[float | None] = mapped_column(Float, nullable=True)
    delta_rvi: Mapped[float | None] = mapped_column(Float, nullable=True)

    valid_pixel_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    radar_vegetation_proxy: Mapped[str | None] = mapped_column(String(40), nullable=True)
    radar_moisture_proxy: Mapped[str | None] = mapped_column(String(40), nullable=True)

    vv_cog_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    vh_cog_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    rvi_cog_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    provider: Mapped[str] = mapped_column(
        String(60), nullable=False, default="planetary_computer_s1_rtc"
    )
    preprocessing_summary: Mapped[str] = mapped_column(Text, nullable=False)
    speckle_filter: Mapped[str] = mapped_column(
        String(50), nullable=False, default="lee_3x3_linear_enl_4.4"
    )
    provenance_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ── Landsat 8/9 Collection 2 L2 Observations ────────────────────────


class LandsatObservation(Base):
    """Field-level Landsat 8/9 Collection 2 Level-2 SR + Surface Temperature observation."""

    __tablename__ = "landsat_observations"
    __table_args__ = (
        UniqueConstraint(
            "field_id",
            "acquisition_date",
            "platform",
            name="uq_landsat_field_date_platform",
        ),
        Index("idx_landsat_obs_field_date", "field_id", "acquisition_date"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("fields.id", ondelete="CASCADE"),
        nullable=False,
    )
    scene_id: Mapped[str] = mapped_column(String(120), nullable=False)
    acquisition_date: Mapped[_date] = mapped_column(Date, nullable=False)
    acquisition_datetime: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    platform: Mapped[str] = mapped_column(String(30), nullable=False)
    wrs_path: Mapped[int | None] = mapped_column(Integer, nullable=True)
    wrs_row: Mapped[int | None] = mapped_column(Integer, nullable=True)
    collection_tier: Mapped[str | None] = mapped_column(String(16), nullable=True)
    cloud_cover_scene_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    sun_elevation_deg: Mapped[float | None] = mapped_column(Float, nullable=True)

    optical_resolution_m: Mapped[float] = mapped_column(Float, nullable=False, default=30.0)
    thermal_native_resolution_m: Mapped[float] = mapped_column(Float, nullable=False, default=100.0)
    thermal_distributed_resolution_m: Mapped[float] = mapped_column(Float, nullable=False, default=30.0)
    independent_thermal_pixels_est: Mapped[float | None] = mapped_column(Float, nullable=True)
    small_field_thermal_warning: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    valid_pixel_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    clear_pixel_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_pixel_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cloud_masked_pixel_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    radsat_masked_pixel_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    st_qa_kelvin_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    emissivity_mean: Mapped[float | None] = mapped_column(Float, nullable=True)

    blue_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    green_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    red_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    nir_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    swir1_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    swir2_mean: Mapped[float | None] = mapped_column(Float, nullable=True)

    ndvi_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    ndvi_median: Mapped[float | None] = mapped_column(Float, nullable=True)
    ndvi_stddev: Mapped[float | None] = mapped_column(Float, nullable=True)
    evi_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    evi_median: Mapped[float | None] = mapped_column(Float, nullable=True)
    savi_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    savi_median: Mapped[float | None] = mapped_column(Float, nullable=True)
    ndwi_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    ndwi_median: Mapped[float | None] = mapped_column(Float, nullable=True)
    ndmi_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    ndmi_median: Mapped[float | None] = mapped_column(Float, nullable=True)
    bsi_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    bsi_median: Mapped[float | None] = mapped_column(Float, nullable=True)
    bsi_stddev: Mapped[float | None] = mapped_column(Float, nullable=True)

    lst_c_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    lst_c_median: Mapped[float | None] = mapped_column(Float, nullable=True)
    lst_c_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    lst_c_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    lst_c_stddev: Mapped[float | None] = mapped_column(Float, nullable=True)
    lst_k_mean: Mapped[float | None] = mapped_column(Float, nullable=True)

    delta_ndvi: Mapped[float | None] = mapped_column(Float, nullable=True)
    delta_ndmi: Mapped[float | None] = mapped_column(Float, nullable=True)
    delta_lst_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    thermal_stress_proxy: Mapped[str | None] = mapped_column(String(50), nullable=True)

    rgb_cog_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    ndvi_cog_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    ndmi_cog_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    lst_cog_uri: Mapped[str | None] = mapped_column(Text, nullable=True)

    provider: Mapped[str] = mapped_column(
        String(60), nullable=False, default="planetary_computer_landsat_c2_l2"
    )
    preprocessing_summary: Mapped[str] = mapped_column(Text, nullable=False)
    provenance_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ── Field Projected-UTM Terrain Cache ────────────────────────────────


class FieldTerrain(Base):
    """Cached Copernicus DEM GLO-30 terrain features in local WGS84 UTM meters."""

    __tablename__ = "field_terrain"
    __table_args__ = (UniqueConstraint("field_id", name="uq_field_terrain_field"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("fields.id", ondelete="CASCADE"),
        nullable=False,
    )
    dem_source: Mapped[str] = mapped_column(String(40), nullable=False, default="cop-dem-glo-30")
    crs_epsg: Mapped[int] = mapped_column(Integer, nullable=False)
    resolution_m: Mapped[float] = mapped_column(Float, nullable=False, default=30.0)
    local_context_km: Mapped[float] = mapped_column(Float, nullable=False, default=3.0)

    elevation_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    elevation_median_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    elevation_min_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    elevation_max_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    elevation_stddev_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    relief_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    slope_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    slope_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    aspect_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    northness: Mapped[float | None] = mapped_column(Float, nullable=True)
    eastness: Mapped[float | None] = mapped_column(Float, nullable=True)
    tri_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    tpi_150m: Mapped[float | None] = mapped_column(Float, nullable=True)
    tpi_300m: Mapped[float | None] = mapped_column(Float, nullable=True)
    profile_curvature: Mapped[float | None] = mapped_column(Float, nullable=True)
    plan_curvature: Mapped[float | None] = mapped_column(Float, nullable=True)
    mean_curvature: Mapped[float | None] = mapped_column(Float, nullable=True)
    twi_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    landform_class: Mapped[str | None] = mapped_column(String(50), nullable=True)
    drainage_proxy_label: Mapped[str | None] = mapped_column(String(80), nullable=True)
    warnings_json: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    provenance_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ── Isolated Experimental AI Soil Predictions (Phase 8 Step 6) ───────
# Strictly separated from SoilGrids (soil_profiles/soil_field_summary),
# WoSIS (wosis_*), and SHC (shc_samples) records.


class AiSoilPredictionJob(Base):
    """Asynchronous AI soil inference job submitted to Redis queue `ai_soil_inference`."""

    __tablename__ = "ai_soil_prediction_jobs"
    __table_args__ = (
        UniqueConstraint("org_id", "idempotency_key", name="uq_ai_soil_jobs_org_idem"),
        Index("idx_ai_soil_jobs_field_created", "field_id", "created_at"),
        Index("idx_ai_soil_jobs_org_status", "org_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("fields.id", ondelete="CASCADE"), nullable=False
    )
    created_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    idempotency_key: Mapped[str] = mapped_column(String(120), nullable=False)
    model_id: Mapped[str] = mapped_column(String(80), nullable=False)
    input_mode: Mapped[str] = mapped_column(String(40), nullable=False, default="dev_fixture")
    sampling_mode: Mapped[str] = mapped_column(String(30), nullable=False, default="max_interior")
    reference_date: Mapped[str | None] = mapped_column(String(20), nullable=True)
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="pending")
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=2)
    timeout_s: Mapped[int] = mapped_column(Integer, nullable=False, default=60)
    worker_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(80), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    request_params_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    provenance_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class AiSoilPrediction(Base):
    """Experimental AI soil estimate record (zero fake confidence/intervals, zero prod auth)."""

    __tablename__ = "ai_soil_predictions"
    __table_args__ = (
        UniqueConstraint("job_id", "target_variable", name="uq_ai_soil_preds_job_target"),
        Index("idx_ai_soil_preds_field_created", "field_id", "created_at"),
        Index("idx_ai_soil_preds_org_model", "org_id", "model_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")
    )
    job_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("ai_soil_prediction_jobs.id", ondelete="CASCADE"),
        nullable=False,
    )
    org_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orgs.id"), nullable=False
    )
    field_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("fields.id", ondelete="CASCADE"), nullable=False
    )
    model_id: Mapped[str] = mapped_column(String(80), nullable=False)
    model_artifact_version: Mapped[str] = mapped_column(String(60), nullable=False)
    model_checksum_sha256_prefix16: Mapped[str] = mapped_column(String(16), nullable=False)
    runtime_id: Mapped[str] = mapped_column(String(40), nullable=False)
    target_variable: Mapped[str] = mapped_column(String(30), nullable=False)
    output_unit: Mapped[str] = mapped_column(String(100), nullable=False)
    predicted_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_value_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    display_eligible: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    reliability_tier: Mapped[str] = mapped_column(String(40), nullable=False)
    reliability_flags_json: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    suppression_reasons_json: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    feature_availability_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    ood_warnings_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    spatial_compatibility_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    temporal_usability_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    reference_date: Mapped[str | None] = mapped_column(String(20), nullable=True)
    data_provenance_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    scientific_context_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    calibration_status: Mapped[str] = mapped_column(
        String(50), nullable=False, default="CALIBRATION_UNAVAILABLE_BLOCKED"
    )
    calibrated_prediction_interval_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    calibrated_confidence_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    experimental_disclaimer: Mapped[str] = mapped_column(Text, nullable=False)
    experimental_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    production_serving_authorized: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    execution_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
