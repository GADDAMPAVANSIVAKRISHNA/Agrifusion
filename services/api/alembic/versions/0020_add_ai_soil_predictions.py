"""Add isolated ai_soil_prediction_jobs and ai_soil_predictions tables.

Revision ID: 0020
Revises: 0019
Create Date: 2026-12-19

Strictly non-destructive: zero alterations to existing tables, SoilGrids, WoSIS, SHC, or fields.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0020"
down_revision: Union[str, None] = "0019"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "ai_soil_prediction_jobs",
        sa.Column("id", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=False),
        sa.Column("org_id", sa.UUID(), nullable=False),
        sa.Column("field_id", sa.UUID(), nullable=False),
        sa.Column("created_by", sa.UUID(), nullable=False),
        sa.Column("idempotency_key", sa.String(length=120), nullable=False),
        sa.Column("model_id", sa.String(length=80), nullable=False),
        sa.Column("input_mode", sa.String(length=40), nullable=False, server_default=sa.text("'dev_fixture'")),
        sa.Column("sampling_mode", sa.String(length=30), nullable=False, server_default=sa.text("'max_interior'")),
        sa.Column("reference_date", sa.String(length=20), nullable=True),
        sa.Column("status", sa.String(length=40), nullable=False, server_default=sa.text("'pending'")),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default=sa.text("2")),
        sa.Column("timeout_s", sa.Integer(), nullable=False, server_default=sa.text("60")),
        sa.Column("worker_id", sa.String(length=80), nullable=True),
        sa.Column("error_code", sa.String(length=80), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("request_params_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("provenance_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["org_id"], ["orgs.id"]),
        sa.ForeignKeyConstraint(["field_id"], ["fields.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["created_by"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("org_id", "idempotency_key", name="uq_ai_soil_jobs_org_idem"),
    )
    op.create_index("idx_ai_soil_jobs_field_created", "ai_soil_prediction_jobs", ["field_id", "created_at"])
    op.create_index("idx_ai_soil_jobs_org_status", "ai_soil_prediction_jobs", ["org_id", "status"])

    op.create_table(
        "ai_soil_predictions",
        sa.Column("id", sa.UUID(), server_default=sa.text("uuid_generate_v4()"), nullable=False),
        sa.Column("job_id", sa.UUID(), nullable=False),
        sa.Column("org_id", sa.UUID(), nullable=False),
        sa.Column("field_id", sa.UUID(), nullable=False),
        sa.Column("model_id", sa.String(length=80), nullable=False),
        sa.Column("model_artifact_version", sa.String(length=60), nullable=False),
        sa.Column("model_checksum_sha256_prefix16", sa.String(length=16), nullable=False),
        sa.Column("runtime_id", sa.String(length=40), nullable=False),
        sa.Column("target_variable", sa.String(length=30), nullable=False),
        sa.Column("output_unit", sa.String(length=100), nullable=False),
        sa.Column("predicted_value", sa.Float(), nullable=True),
        sa.Column("raw_value_available", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("display_eligible", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("reliability_tier", sa.String(length=40), nullable=False),
        sa.Column("reliability_flags_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("suppression_reasons_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("feature_availability_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("ood_warnings_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("spatial_compatibility_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("temporal_usability_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("reference_date", sa.String(length=20), nullable=True),
        sa.Column("data_provenance_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("scientific_context_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("calibration_status", sa.String(length=50), nullable=False, server_default=sa.text("'CALIBRATION_UNAVAILABLE_BLOCKED'")),
        sa.Column("calibrated_prediction_interval_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("calibrated_confidence_pct", sa.Float(), nullable=True),
        sa.Column("experimental_disclaimer", sa.Text(), nullable=False),
        sa.Column("experimental_only", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("production_serving_authorized", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("execution_latency_ms", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["ai_soil_prediction_jobs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["org_id"], ["orgs.id"]),
        sa.ForeignKeyConstraint(["field_id"], ["fields.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("job_id", "target_variable", name="uq_ai_soil_preds_job_target"),
        sa.CheckConstraint("experimental_only = true", name="ck_ai_soil_preds_experimental_only"),
        sa.CheckConstraint("production_serving_authorized = false", name="ck_ai_soil_preds_no_prod_auth"),
        sa.CheckConstraint("calibrated_confidence_pct IS NULL", name="ck_ai_soil_preds_no_fake_conf"),
        sa.CheckConstraint("calibrated_prediction_interval_json IS NULL", name="ck_ai_soil_preds_no_fake_pi"),
    )
    op.create_index("idx_ai_soil_preds_field_created", "ai_soil_predictions", ["field_id", "created_at"])
    op.create_index("idx_ai_soil_preds_org_model", "ai_soil_predictions", ["org_id", "model_id"])


def downgrade() -> None:
    op.drop_index("idx_ai_soil_preds_org_model", table_name="ai_soil_predictions")
    op.drop_index("idx_ai_soil_preds_field_created", table_name="ai_soil_predictions")
    op.drop_table("ai_soil_predictions")
    op.drop_index("idx_ai_soil_jobs_org_status", table_name="ai_soil_prediction_jobs")
    op.drop_index("idx_ai_soil_jobs_field_created", table_name="ai_soil_prediction_jobs")
    op.drop_table("ai_soil_prediction_jobs")
