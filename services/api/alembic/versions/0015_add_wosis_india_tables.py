"""Add ISRIC WoSIS India reference soil tables (measured ground truth, separate from SoilGrids).

Revision ID: 0015
Revises: 0014
Create Date: 2026-12-09
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from geoalchemy2 import Geometry
from sqlalchemy.dialects import postgresql

revision: str = "0015"
down_revision: Union[str, None] = "0014"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "wosis_sites",
        sa.Column("id", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=False),
        sa.Column("wosis_site_id", sa.Integer(), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("geom", Geometry("POINT", srid=4326, spatial_index=False), nullable=False),
        sa.Column("positional_uncertainty_label", sa.String(length=40), nullable=False),
        sa.Column("uncertainty_min_m", sa.Integer(), nullable=True),
        sa.Column("uncertainty_max_m", sa.Integer(), nullable=True),
        sa.Column("is_location_uncertain", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("country_name", sa.String(length=60), nullable=False, server_default=sa.text("'India'")),
        sa.Column("region", sa.String(length=80), nullable=True),
        sa.Column("continent", sa.String(length=40), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("wosis_site_id"),
    )
    op.create_index("idx_wosis_sites_uncertain", "wosis_sites", ["is_location_uncertain"])
    op.execute("CREATE INDEX idx_wosis_sites_geom ON wosis_sites USING GIST (geom);")

    op.create_table(
        "wosis_profiles",
        sa.Column("id", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=False),
        sa.Column("wosis_profile_id", sa.Integer(), nullable=False),
        sa.Column("profile_code", sa.String(length=80), nullable=True),
        sa.Column("site_id", sa.UUID(), nullable=False),
        sa.Column("wosis_site_id", sa.Integer(), nullable=False),
        sa.Column("dataset_code", sa.String(length=50), nullable=False),
        sa.Column("sampling_year", sa.Integer(), nullable=True),
        sa.Column("sampling_month", sa.Integer(), nullable=True),
        sa.Column("sampling_day", sa.Integer(), nullable=True),
        sa.Column("sampling_date_str", sa.String(length=20), nullable=True),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("geom", Geometry("POINT", srid=4326, spatial_index=False), nullable=False),
        sa.Column("positional_uncertainty_label", sa.String(length=40), nullable=False),
        sa.Column("is_location_uncertain", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("wrb_reference_soil_group", sa.String(length=80), nullable=True),
        sa.Column("wrb_publication_year", sa.Integer(), nullable=True),
        sa.Column("fao_major_group", sa.String(length=80), nullable=True),
        sa.Column("fao_soil_unit", sa.String(length=80), nullable=True),
        sa.Column("usda_order_name", sa.String(length=80), nullable=True),
        sa.Column("usda_suborder", sa.String(length=80), nullable=True),
        sa.Column("usda_great_group", sa.String(length=80), nullable=True),
        sa.Column("usda_subgroup", sa.String(length=120), nullable=True),
        sa.Column("primary_licence", sa.String(length=200), nullable=True),
        sa.Column("metadata_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["site_id"], ["wosis_sites.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("wosis_profile_id"),
    )
    op.create_index("idx_wosis_profiles_site", "wosis_profiles", ["wosis_site_id"])
    op.create_index("idx_wosis_profiles_dataset", "wosis_profiles", ["dataset_code"])
    op.create_index("idx_wosis_profiles_uncertain", "wosis_profiles", ["is_location_uncertain"])
    op.execute("CREATE INDEX idx_wosis_profiles_geom ON wosis_profiles USING GIST (geom);")

    op.create_table(
        "wosis_observations",
        sa.Column("id", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=False),
        sa.Column("wosis_profile_id", sa.Integer(), nullable=False),
        sa.Column("wosis_layer_id", sa.Integer(), nullable=False),
        sa.Column("layer_name", sa.String(length=40), nullable=True),
        sa.Column("upper_depth_cm", sa.Float(), nullable=False),
        sa.Column("lower_depth_cm", sa.Float(), nullable=False),
        sa.Column("organic_surface", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("property_code", sa.String(length=30), nullable=False),
        sa.Column("property_group", sa.String(length=40), nullable=False),
        sa.Column("value_avg", sa.Float(), nullable=False),
        sa.Column("raw_values_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("replicate_count", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("unit", sa.String(length=20), nullable=False),
        sa.Column("method_summary", sa.String(length=255), nullable=False),
        sa.Column("method_options_raw", sa.Text(), nullable=True),
        sa.Column("dataset_id", sa.String(length=50), nullable=False),
        sa.Column("observation_date_str", sa.String(length=20), nullable=True),
        sa.Column("licence", sa.String(length=200), nullable=True),
        sa.Column("source_file", sa.String(length=120), nullable=False),
        sa.ForeignKeyConstraint(["wosis_profile_id"], ["wosis_profiles.wosis_profile_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("wosis_layer_id", "property_code", name="uq_wosis_obs_layer_prop"),
    )
    op.create_index("idx_wosis_obs_profile", "wosis_observations", ["wosis_profile_id"])
    op.create_index("idx_wosis_obs_prop", "wosis_observations", ["property_code"])
    op.create_index("idx_wosis_obs_group", "wosis_observations", ["property_group"])

    op.create_table(
        "wosis_ml_horizons",
        sa.Column("id", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=False),
        sa.Column("wosis_layer_id", sa.Integer(), nullable=False),
        sa.Column("wosis_profile_id", sa.Integer(), nullable=False),
        sa.Column("wosis_site_id", sa.Integer(), nullable=False),
        sa.Column("profile_code", sa.String(length=80), nullable=True),
        sa.Column("dataset_code", sa.String(length=50), nullable=False),
        sa.Column("layer_name", sa.String(length=40), nullable=True),
        sa.Column("upper_depth_cm", sa.Float(), nullable=False),
        sa.Column("lower_depth_cm", sa.Float(), nullable=False),
        sa.Column("midpoint_depth_cm", sa.Float(), nullable=False),
        sa.Column("thickness_cm", sa.Float(), nullable=False),
        sa.Column("organic_surface", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("geom", Geometry("POINT", srid=4326, spatial_index=False), nullable=False),
        sa.Column("positional_uncertainty_label", sa.String(length=40), nullable=False),
        sa.Column("is_location_uncertain", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("ml_spatial_eligible", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("sampling_year", sa.Integer(), nullable=True),
        sa.Column("sampling_date_str", sa.String(length=20), nullable=True),
        sa.Column("wrb_reference_soil_group", sa.String(length=80), nullable=True),
        sa.Column("usda_order_name", sa.String(length=80), nullable=True),
        sa.Column("primary_licence", sa.String(length=200), nullable=True),
        sa.Column("ph_h2o", sa.Float(), nullable=True),
        sa.Column("ph_h2o_method", sa.String(length=255), nullable=True),
        sa.Column("ph_cacl2", sa.Float(), nullable=True),
        sa.Column("ph_cacl2_method", sa.String(length=255), nullable=True),
        sa.Column("ph_kcl", sa.Float(), nullable=True),
        sa.Column("ph_kcl_method", sa.String(length=255), nullable=True),
        sa.Column("soc_g_kg", sa.Float(), nullable=True),
        sa.Column("soc_method", sa.String(length=255), nullable=True),
        sa.Column("nitrogen_g_kg", sa.Float(), nullable=True),
        sa.Column("nitrogen_method", sa.String(length=255), nullable=True),
        sa.Column("phosphorus_retention_pct", sa.Float(), nullable=True),
        sa.Column("caco3_g_kg", sa.Float(), nullable=True),
        sa.Column("caco3_method", sa.String(length=255), nullable=True),
        sa.Column("cec_cmol_kg", sa.Float(), nullable=True),
        sa.Column("cec_method", sa.String(length=255), nullable=True),
        sa.Column("ecec_cmol_kg", sa.Float(), nullable=True),
        sa.Column("ec_1_2_ds_m", sa.Float(), nullable=True),
        sa.Column("ec_1_2_5_ds_m", sa.Float(), nullable=True),
        sa.Column("ec_sat_paste_ds_m", sa.Float(), nullable=True),
        sa.Column("clay_pct", sa.Float(), nullable=True),
        sa.Column("silt_pct", sa.Float(), nullable=True),
        sa.Column("sand_pct", sa.Float(), nullable=True),
        sa.Column("texture_method", sa.String(length=255), nullable=True),
        sa.Column("texture_class_usda", sa.String(length=30), nullable=True),
        sa.Column("texture_sum_pct", sa.Float(), nullable=True),
        sa.Column("texture_closure_ok", sa.Boolean(), nullable=True),
        sa.Column("bd_fine_oven_dry_kg_dm3", sa.Float(), nullable=True),
        sa.Column("bd_fine_method", sa.String(length=255), nullable=True),
        sa.Column("bd_fine_33kpa_kg_dm3", sa.Float(), nullable=True),
        sa.Column("bd_whole_oven_dry_kg_dm3", sa.Float(), nullable=True),
        sa.Column("wc_33kpa_vol_pct", sa.Float(), nullable=True),
        sa.Column("wc_1500kpa_vol_pct", sa.Float(), nullable=True),
        sa.Column("water_ret_vol_method", sa.String(length=255), nullable=True),
        sa.Column("awc_measured_vol_pct", sa.Float(), nullable=True),
        sa.Column("wc_33kpa_grav_pct", sa.Float(), nullable=True),
        sa.Column("wc_1500kpa_grav_pct", sa.Float(), nullable=True),
        sa.Column("has_ph", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("has_soc", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("has_nitrogen", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("has_texture", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("has_water_retention", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("measured_property_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("available_properties_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.ForeignKeyConstraint(["wosis_profile_id"], ["wosis_profiles.wosis_profile_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("wosis_layer_id"),
    )
    op.create_index("idx_wosis_ml_profile", "wosis_ml_horizons", ["wosis_profile_id"])
    op.create_index("idx_wosis_ml_spatial_eligible", "wosis_ml_horizons", ["ml_spatial_eligible"])
    op.create_index("idx_wosis_ml_depth", "wosis_ml_horizons", ["upper_depth_cm", "lower_depth_cm"])
    op.execute("CREATE INDEX idx_wosis_ml_horizons_geom ON wosis_ml_horizons USING GIST (geom);")


def downgrade() -> None:
    op.drop_index("idx_wosis_ml_horizons_geom", table_name="wosis_ml_horizons")
    op.drop_index("idx_wosis_ml_depth", table_name="wosis_ml_horizons")
    op.drop_index("idx_wosis_ml_spatial_eligible", table_name="wosis_ml_horizons")
    op.drop_index("idx_wosis_ml_profile", table_name="wosis_ml_horizons")
    op.drop_table("wosis_ml_horizons")

    op.drop_index("idx_wosis_obs_group", table_name="wosis_observations")
    op.drop_index("idx_wosis_obs_prop", table_name="wosis_observations")
    op.drop_index("idx_wosis_obs_profile", table_name="wosis_observations")
    op.drop_table("wosis_observations")

    op.drop_index("idx_wosis_profiles_geom", table_name="wosis_profiles")
    op.drop_index("idx_wosis_profiles_uncertain", table_name="wosis_profiles")
    op.drop_index("idx_wosis_profiles_dataset", table_name="wosis_profiles")
    op.drop_index("idx_wosis_profiles_site", table_name="wosis_profiles")
    op.drop_table("wosis_profiles")

    op.drop_index("idx_wosis_sites_geom", table_name="wosis_sites")
    op.drop_index("idx_wosis_sites_uncertain", table_name="wosis_sites")
    op.drop_table("wosis_sites")
