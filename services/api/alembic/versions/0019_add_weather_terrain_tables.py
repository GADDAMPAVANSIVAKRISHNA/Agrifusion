"""Add relative_humidity_mean & source_dataset to weather_daily + field_terrain cache table.

Revision ID: 0019
Revises: 0018
Create Date: 2026-12-10
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0019"
down_revision: Union[str, None] = "0018"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("weather_daily", sa.Column("relative_humidity_mean", sa.Float(), nullable=True))
    op.add_column("weather_daily", sa.Column("source_dataset", sa.String(length=50), nullable=True))

    op.create_table(
        "field_terrain",
        sa.Column("id", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=False),
        sa.Column("org_id", sa.UUID(), nullable=False),
        sa.Column("field_id", sa.UUID(), nullable=False),
        sa.Column("dem_source", sa.String(length=40), nullable=False, server_default=sa.text("'cop-dem-glo-30'")),
        sa.Column("crs_epsg", sa.Integer(), nullable=False),
        sa.Column("resolution_m", sa.Float(), nullable=False, server_default=sa.text("30.0")),
        sa.Column("local_context_km", sa.Float(), nullable=False, server_default=sa.text("3.0")),
        sa.Column("elevation_m", sa.Float(), nullable=True),
        sa.Column("elevation_median_m", sa.Float(), nullable=True),
        sa.Column("elevation_min_m", sa.Float(), nullable=True),
        sa.Column("elevation_max_m", sa.Float(), nullable=True),
        sa.Column("elevation_stddev_m", sa.Float(), nullable=True),
        sa.Column("relief_m", sa.Float(), nullable=True),
        sa.Column("slope_deg", sa.Float(), nullable=True),
        sa.Column("slope_pct", sa.Float(), nullable=True),
        sa.Column("aspect_deg", sa.Float(), nullable=True),
        sa.Column("northness", sa.Float(), nullable=True),
        sa.Column("eastness", sa.Float(), nullable=True),
        sa.Column("tri_m", sa.Float(), nullable=True),
        sa.Column("tpi_150m", sa.Float(), nullable=True),
        sa.Column("tpi_300m", sa.Float(), nullable=True),
        sa.Column("profile_curvature", sa.Float(), nullable=True),
        sa.Column("plan_curvature", sa.Float(), nullable=True),
        sa.Column("mean_curvature", sa.Float(), nullable=True),
        sa.Column("twi_mean", sa.Float(), nullable=True),
        sa.Column("landform_class", sa.String(length=50), nullable=True),
        sa.Column("drainage_proxy_label", sa.String(length=80), nullable=True),
        sa.Column("warnings_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("provenance_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("computed_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["field_id"], ["fields.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["org_id"], ["orgs.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("field_id", name="uq_field_terrain_field"),
    )


def downgrade() -> None:
    op.drop_table("field_terrain")
    op.drop_column("weather_daily", "source_dataset")
    op.drop_column("weather_daily", "relative_humidity_mean")
