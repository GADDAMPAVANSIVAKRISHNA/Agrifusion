"""Add India Soil Health Card (SLUSI CC0-1.0 point samples + DAC village aggregates) tables.

Revision ID: 0016
Revises: 0015
Create Date: 2026-12-09
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from geoalchemy2 import Geometry
from sqlalchemy.dialects import postgresql

revision: str = "0016"
down_revision: Union[str, None] = "0015"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "shc_samples",
        sa.Column("slusi_id", sa.String(length=80), nullable=False),
        sa.Column("computed_id", sa.String(length=64), nullable=True),
        sa.Column("cycle", sa.String(length=16), nullable=False),
        sa.Column("sample_date", sa.Date(), nullable=True),
        sa.Column("state_code", sa.String(length=10), nullable=False),
        sa.Column("state_name", sa.String(length=80), nullable=True),
        sa.Column("district_code", sa.String(length=10), nullable=False),
        sa.Column("district_name", sa.String(length=100), nullable=True),
        sa.Column("subdistrict_name", sa.String(length=100), nullable=True),
        sa.Column("village_name", sa.String(length=120), nullable=True),
        sa.Column("survey_no", sa.String(length=80), nullable=True),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("geom", Geometry("POINT", srid=4326, spatial_index=False), nullable=False),
        sa.Column("n_kg_ha", sa.Float(), nullable=True),
        sa.Column("p_kg_ha", sa.Float(), nullable=True),
        sa.Column("k_kg_ha", sa.Float(), nullable=True),
        sa.Column("oc_pct", sa.Float(), nullable=True),
        sa.Column("ph", sa.Float(), nullable=True),
        sa.Column("ec_ds_m", sa.Float(), nullable=True),
        sa.Column("s_ppm", sa.Float(), nullable=True),
        sa.Column("zn_ppm", sa.Float(), nullable=True),
        sa.Column("fe_ppm", sa.Float(), nullable=True),
        sa.Column("cu_ppm", sa.Float(), nullable=True),
        sa.Column("mn_ppm", sa.Float(), nullable=True),
        sa.Column("b_ppm", sa.Float(), nullable=True),
        sa.Column("outlier_flags_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("outlier_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("ml_base_eligible", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("pk_ml_advisory", sa.String(length=50), nullable=False, server_default=sa.text("'auxiliary_management_sensitive'")),
        sa.Column("source", sa.String(length=40), nullable=False, server_default=sa.text("'slusi_bharatlas'")),
        sa.Column("licence", sa.String(length=40), nullable=False, server_default=sa.text("'CC0-1.0'")),
        sa.PrimaryKeyConstraint("slusi_id"),
    )
    op.create_index("idx_shc_samples_state_dist", "shc_samples", ["state_code", "district_code"])
    op.create_index("idx_shc_samples_cycle", "shc_samples", ["cycle"])
    op.create_index("idx_shc_samples_ml_eligible", "shc_samples", ["ml_base_eligible"])
    op.execute("CREATE INDEX idx_shc_samples_geom ON shc_samples USING GIST (geom);")

    op.create_table(
        "shc_village_aggregates",
        sa.Column("id", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=False),
        sa.Column("year", sa.String(length=16), nullable=False),
        sa.Column("state_code", sa.String(length=10), nullable=False),
        sa.Column("state_name", sa.String(length=80), nullable=False),
        sa.Column("district_code", sa.String(length=10), nullable=False),
        sa.Column("district_name", sa.String(length=100), nullable=False),
        sa.Column("block_code", sa.String(length=16), nullable=False),
        sa.Column("block_name", sa.String(length=100), nullable=False),
        sa.Column("village_code", sa.String(length=20), nullable=False),
        sa.Column("village_name", sa.String(length=120), nullable=False),
        sa.Column("spatial_granularity", sa.String(length=30), nullable=False, server_default=sa.text("'village_aggregate'")),
        sa.Column("has_gps", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("n_high", sa.Integer(), nullable=True),
        sa.Column("n_medium", sa.Integer(), nullable=True),
        sa.Column("n_low", sa.Integer(), nullable=True),
        sa.Column("p_high", sa.Integer(), nullable=True),
        sa.Column("p_medium", sa.Integer(), nullable=True),
        sa.Column("p_low", sa.Integer(), nullable=True),
        sa.Column("k_high", sa.Integer(), nullable=True),
        sa.Column("k_medium", sa.Integer(), nullable=True),
        sa.Column("k_low", sa.Integer(), nullable=True),
        sa.Column("oc_high", sa.Integer(), nullable=True),
        sa.Column("oc_medium", sa.Integer(), nullable=True),
        sa.Column("oc_low", sa.Integer(), nullable=True),
        sa.Column("ph_acidic", sa.Integer(), nullable=True),
        sa.Column("ph_neutral", sa.Integer(), nullable=True),
        sa.Column("ph_alkaline", sa.Integer(), nullable=True),
        sa.Column("ec_non_saline", sa.Integer(), nullable=True),
        sa.Column("ec_saline", sa.Integer(), nullable=True),
        sa.Column("s_sufficient", sa.Integer(), nullable=True),
        sa.Column("s_deficient", sa.Integer(), nullable=True),
        sa.Column("zn_sufficient", sa.Integer(), nullable=True),
        sa.Column("zn_deficient", sa.Integer(), nullable=True),
        sa.Column("fe_sufficient", sa.Integer(), nullable=True),
        sa.Column("fe_deficient", sa.Integer(), nullable=True),
        sa.Column("cu_sufficient", sa.Integer(), nullable=True),
        sa.Column("cu_deficient", sa.Integer(), nullable=True),
        sa.Column("mn_sufficient", sa.Integer(), nullable=True),
        sa.Column("mn_deficient", sa.Integer(), nullable=True),
        sa.Column("b_sufficient", sa.Integer(), nullable=True),
        sa.Column("b_deficient", sa.Integer(), nullable=True),
        sa.Column("total_macro_samples", sa.Integer(), nullable=True),
        sa.Column("source", sa.String(length=80), nullable=False, server_default=sa.text("'dac_shc_village_analysis'")),
        sa.Column("licence", sa.String(length=80), nullable=False, server_default=sa.text("'NDSAP / Gov. of India Open Data (soilhealth.dac.gov.in)'")),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("year", "state_code", "district_code", "block_code", "village_code", name="uq_shc_village_year"),
    )
    op.create_index("idx_shc_village_state_dist", "shc_village_aggregates", ["state_code", "district_code"])
    op.create_index("idx_shc_village_name", "shc_village_aggregates", ["village_name"])

    op.create_table(
        "shc_district_summaries",
        sa.Column("id", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=False),
        sa.Column("state_code", sa.String(length=10), nullable=False),
        sa.Column("state_name", sa.String(length=80), nullable=True),
        sa.Column("district_code", sa.String(length=10), nullable=False),
        sa.Column("district_name", sa.String(length=100), nullable=True),
        sa.Column("cycle", sa.String(length=16), nullable=False),
        sa.Column("slusi_sample_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("ml_eligible_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("village_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("village_macro_tests", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("medians_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("state_code", "district_code", "cycle", name="uq_shc_district_cycle"),
    )
    op.create_index("idx_shc_dist_state", "shc_district_summaries", ["state_code"])


def downgrade() -> None:
    op.drop_index("idx_shc_dist_state", table_name="shc_district_summaries")
    op.drop_table("shc_district_summaries")

    op.drop_index("idx_shc_village_name", table_name="shc_village_aggregates")
    op.drop_index("idx_shc_village_state_dist", table_name="shc_village_aggregates")
    op.drop_table("shc_village_aggregates")

    op.drop_index("idx_shc_samples_geom", table_name="shc_samples")
    op.drop_index("idx_shc_samples_ml_eligible", table_name="shc_samples")
    op.drop_index("idx_shc_samples_cycle", table_name="shc_samples")
    op.drop_index("idx_shc_samples_state_dist", table_name="shc_samples")
    op.drop_table("shc_samples")
