"""Shared explanation leases over durable verified runs."""
from alembic import op
from sqlalchemy import JSON, CheckConstraint, Column, DateTime, ForeignKey, Integer, String, func

revision = "0137_explanation_queue"
down_revision = "0136_file_document_provenance"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "explanation_queue",
        Column("run_id", String(64), ForeignKey("brain_run.brain_run_id"), primary_key=True),
        Column("tenant_id", String(128), nullable=False),
        Column("workspace_id", String(128), nullable=False),
        Column("user_id", String(128), nullable=False),
        Column("status", String(24), nullable=False),
        Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
        Column("expires_at", DateTime(timezone=True), nullable=False),
        Column("lease_owner", String(64)),
        Column("lease_expires_at", DateTime(timezone=True)),
        Column("attempt_count", Integer, nullable=False, server_default="0"),
        Column("result_reference", String(128), nullable=False),
        Column("error_code", String(48)),
        Column("binding", JSON, nullable=False),
        Column("projection", JSON, nullable=False),
        Column("delivery", JSON, nullable=False),
        Column("wait_ms", Integer, nullable=False, server_default="0"),
        CheckConstraint("status IN ('queued','leased','dispatching','completed','unavailable',"
                        "'capacity_exceeded','cancelled')", name="ck_explanation_state"),
        CheckConstraint("(status IN ('leased','dispatching') AND lease_owner IS NOT NULL AND "
                        "lease_expires_at IS NOT NULL) OR (status NOT IN ('leased','dispatching') "
                        "AND lease_owner IS NULL AND lease_expires_at IS NULL)", name="ck_explanation_lease"),
    )
    op.create_index("ix_explanation_fifo", "explanation_queue", ["status", "created_at", "run_id"])
    op.create_index("ix_explanation_expiry", "explanation_queue", ["expires_at"])


def downgrade():
    # Drain jobs and retain receipts until expiry before rolling the application back.
    if op.get_bind().exec_driver_sql(
        "SELECT 1 FROM explanation_queue WHERE status IN ('queued','leased','dispatching') LIMIT 1"
    ).first():
        raise RuntimeError("Drain explanation work before downgrade")
    op.drop_table("explanation_queue")
