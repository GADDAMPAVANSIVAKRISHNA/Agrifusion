"""Add sar_observations table for Sentinel-1 SAR agricultural monitoring.

Revision ID: 0017
Revises: 0016
Create Date: 2026-12-10
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0017"
down_revision: Union[str, None] = "0016"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "sar_observations",
        sa.Column("id", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=False),
        sa.Column("org_id", sa.UUID(), nullable=False),
        sa.Column("field_id", sa.UUID(), nullable=False),
        sa.Column("scene_id", sa.String(length=120), nullable=False),
        sa.Column("acquisition_date", sa.Date(), nullable=False),
        sa.Column("acquisition_datetime", sa.DateTime(timezone=True), nullable=True),
        sa.Column("platform", sa.String(length=30), nullable=True),
        sa.Column("instrument_mode", sa.String(length=10), nullable=False, server_default=sa.text("'IW'")),
        sa.Column("orbit_state", sa.String(length=20), nullable=False),
        sa.Column("relative_orbit", sa.Integer(), nullable=True),
        sa.Column("absolute_orbit", sa.Integer(), nullable=True),
        sa.Column("incidence_angle_deg", sa.Float(), nullable=True),
        sa.Column("spatial_resolution_m", sa.Float(), nullable=False, server_default=sa.text("10.0")),
        sa.Column("polarizations", sa.String(length=20), nullable=False, server_default=sa.text("'VV,VH'")),
        sa.Column("vv_linear_mean", sa.Float(), nullable=True),
        sa.Column("vh_linear_mean", sa.Float(), nullable=True),
        sa.Column("vv_db_mean", sa.Float(), nullable=True),
        sa.Column("vv_db_median", sa.Float(), nullable=True),
        sa.Column("vv_db_stddev", sa.Float(), nullable=True),
        sa.Column("vh_db_mean", sa.Float(), nullable=True),
        sa.Column("vh_db_median", sa.Float(), nullable=True),
        sa.Column("vh_db_stddev", sa.Float(), nullable=True),
        sa.Column("vv_vh_ratio_linear", sa.Float(), nullable=True),
        sa.Column("vh_vv_ratio_linear", sa.Float(), nullable=True),
        sa.Column("vv_vh_diff_db", sa.Float(), nullable=True),
        sa.Column("rvi_mean", sa.Float(), nullable=True),
        sa.Column("rvi_median", sa.Float(), nullable=True),
        sa.Column("rvi_p10", sa.Float(), nullable=True),
        sa.Column("rvi_p90", sa.Float(), nullable=True),
        sa.Column("rvi_stddev", sa.Float(), nullable=True),
        sa.Column("delta_vv_db", sa.Float(), nullable=True),
        sa.Column("delta_vh_db", sa.Float(), nullable=True),
        sa.Column("delta_rvi", sa.Float(), nullable=True),
        sa.Column("valid_pixel_pct", sa.Float(), nullable=True),
        sa.Column("radar_vegetation_proxy", sa.String(length=40), nullable=True),
        sa.Column("radar_moisture_proxy", sa.String(length=40), nullable=True),
        sa.Column("vv_cog_uri", sa.Text(), nullable=True),
        sa.Column("vh_cog_uri", sa.Text(), nullable=True),
        sa.Column("rvi_cog_uri", sa.Text(), nullable=True),
        sa.Column("provider", sa.String(length=60), nullable=False, server_default=sa.text("'planetary_computer_s1_rtc'")),
        sa.Column("preprocessing_summary", sa.Text(), nullable=False),
        sa.Column("speckle_filter", sa.String(length=50), nullable=False, server_default=sa.text("'lee_3x3_linear_enl_4.4'")),
        sa.Column("provenance_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["field_id"], ["fields.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["org_id"], ["orgs.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "field_id", "acquisition_date", "orbit_state", "relative_orbit",
            name="uq_sar_field_date_orbit",
        ),
    )
    op.create_index("idx_sar_obs_field_date", "sar_observations", ["field_id", "acquisition_date"])


def downgrade() -> None:
    op.drop_index("idx_sar_obs_field_date", table_name="sar_observations")
    op.drop_table("sar_observations")
