"""Add landsat_observations table for Landsat 8/9 Collection 2 L2 monitoring.

Revision ID: 0018
Revises: 0017
Create Date: 2026-12-10
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0018"
down_revision: Union[str, None] = "0017"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "landsat_observations",
        sa.Column("id", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=False),
        sa.Column("org_id", sa.UUID(), nullable=False),
        sa.Column("field_id", sa.UUID(), nullable=False),
        sa.Column("scene_id", sa.String(length=120), nullable=False),
        sa.Column("acquisition_date", sa.Date(), nullable=False),
        sa.Column("acquisition_datetime", sa.DateTime(timezone=True), nullable=True),
        sa.Column("platform", sa.String(length=30), nullable=False),
        sa.Column("wrs_path", sa.Integer(), nullable=True),
        sa.Column("wrs_row", sa.Integer(), nullable=True),
        sa.Column("collection_tier", sa.String(length=16), nullable=True),
        sa.Column("cloud_cover_scene_pct", sa.Float(), nullable=True),
        sa.Column("sun_elevation_deg", sa.Float(), nullable=True),
        sa.Column("optical_resolution_m", sa.Float(), nullable=False, server_default=sa.text("30.0")),
        sa.Column("thermal_native_resolution_m", sa.Float(), nullable=False, server_default=sa.text("100.0")),
        sa.Column("thermal_distributed_resolution_m", sa.Float(), nullable=False, server_default=sa.text("30.0")),
        sa.Column("independent_thermal_pixels_est", sa.Float(), nullable=True),
        sa.Column("small_field_thermal_warning", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("valid_pixel_pct", sa.Float(), nullable=True),
        sa.Column("clear_pixel_count", sa.Integer(), nullable=True),
        sa.Column("total_pixel_count", sa.Integer(), nullable=True),
        sa.Column("cloud_masked_pixel_count", sa.Integer(), nullable=True),
        sa.Column("radsat_masked_pixel_count", sa.Integer(), nullable=True),
        sa.Column("st_qa_kelvin_mean", sa.Float(), nullable=True),
        sa.Column("emissivity_mean", sa.Float(), nullable=True),
        sa.Column("blue_mean", sa.Float(), nullable=True),
        sa.Column("green_mean", sa.Float(), nullable=True),
        sa.Column("red_mean", sa.Float(), nullable=True),
        sa.Column("nir_mean", sa.Float(), nullable=True),
        sa.Column("swir1_mean", sa.Float(), nullable=True),
        sa.Column("swir2_mean", sa.Float(), nullable=True),
        sa.Column("ndvi_mean", sa.Float(), nullable=True),
        sa.Column("ndvi_median", sa.Float(), nullable=True),
        sa.Column("ndvi_stddev", sa.Float(), nullable=True),
        sa.Column("evi_mean", sa.Float(), nullable=True),
        sa.Column("evi_median", sa.Float(), nullable=True),
        sa.Column("savi_mean", sa.Float(), nullable=True),
        sa.Column("savi_median", sa.Float(), nullable=True),
        sa.Column("ndwi_mean", sa.Float(), nullable=True),
        sa.Column("ndwi_median", sa.Float(), nullable=True),
        sa.Column("ndmi_mean", sa.Float(), nullable=True),
        sa.Column("ndmi_median", sa.Float(), nullable=True),
        sa.Column("bsi_mean", sa.Float(), nullable=True),
        sa.Column("bsi_median", sa.Float(), nullable=True),
        sa.Column("bsi_stddev", sa.Float(), nullable=True),
        sa.Column("lst_c_mean", sa.Float(), nullable=True),
        sa.Column("lst_c_median", sa.Float(), nullable=True),
        sa.Column("lst_c_min", sa.Float(), nullable=True),
        sa.Column("lst_c_max", sa.Float(), nullable=True),
        sa.Column("lst_c_stddev", sa.Float(), nullable=True),
        sa.Column("lst_k_mean", sa.Float(), nullable=True),
        sa.Column("delta_ndvi", sa.Float(), nullable=True),
        sa.Column("delta_ndmi", sa.Float(), nullable=True),
        sa.Column("delta_lst_c", sa.Float(), nullable=True),
        sa.Column("thermal_stress_proxy", sa.String(length=50), nullable=True),
        sa.Column("rgb_cog_uri", sa.Text(), nullable=True),
        sa.Column("ndvi_cog_uri", sa.Text(), nullable=True),
        sa.Column("ndmi_cog_uri", sa.Text(), nullable=True),
        sa.Column("lst_cog_uri", sa.Text(), nullable=True),
        sa.Column("provider", sa.String(length=60), nullable=False, server_default=sa.text("'planetary_computer_landsat_c2_l2'")),
        sa.Column("preprocessing_summary", sa.Text(), nullable=False),
        sa.Column("provenance_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["field_id"], ["fields.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["org_id"], ["orgs.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "field_id", "acquisition_date", "platform",
            name="uq_landsat_field_date_platform",
        ),
    )
    op.create_index("idx_landsat_obs_field_date", "landsat_observations", ["field_id", "acquisition_date"])


def downgrade() -> None:
    op.drop_index("idx_landsat_obs_field_date", table_name="landsat_observations")
    op.drop_table("landsat_observations")
