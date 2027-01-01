"""WP-13E/F knowledge federation: sync-lineage ledger + audit trail.

Revision ID: 0104_knowledge_federation
Revises: 0103_knowledge_fabric

Adds two tables that make LightRAG-mediated federation durable and governed:
* ``knowledge_sync_event`` — WP-13E lineage for idempotent, crash-safe,
  loop-preventing propagation across Agent/Simorgh domains.
* ``knowledge_audit_event`` — WP-13F structured audit of every fabric decision.

Additive only: no existing table is altered, so owner-scoped cross-surface
Memory continuity and the WP-13A/C tables are untouched.

Fail-closed downgrade: refuses to drop either table while rows exist — federation
lineage and the audit trail are never silently destroyed by a rollback.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0104_knowledge_federation"
down_revision = "0103_knowledge_fabric"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "knowledge_sync_event",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("event_id", sa.String(length=128), nullable=False),
        sa.Column("idempotency_key", sa.String(length=160), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("origin_domain_id", sa.String(length=96), nullable=False),
        sa.Column("current_domain_id", sa.String(length=96), nullable=False),
        sa.Column("source_hash", sa.String(length=64), nullable=False),
        sa.Column("lineage", sa.JSON(), nullable=False),
        sa.Column("grant_version", sa.Integer(), nullable=True),
        sa.Column("embedding_version", sa.Integer(), nullable=True),
        sa.Column("claim_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("tombstone", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("sync_cursor", sa.String(length=128), nullable=True),
        sa.Column("retry_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("state", sa.String(length=16), nullable=False, server_default="applied"),
        sa.Column("detail", sa.JSON(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index(
        "ux_knowledge_sync_idem", "knowledge_sync_event", ["idempotency_key"], unique=True
    )
    op.create_index(
        "ux_knowledge_sync_event_domain",
        "knowledge_sync_event",
        ["event_id", "current_domain_id"],
        unique=True,
    )
    op.create_index("ix_knowledge_sync_origin", "knowledge_sync_event", ["origin_domain_id"])
    op.create_index("ix_knowledge_sync_current", "knowledge_sync_event", ["current_domain_id"])
    op.create_index("ix_knowledge_sync_tenant", "knowledge_sync_event", ["tenant_id"])

    op.create_table(
        "knowledge_audit_event",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("audit_id", sa.String(length=96), nullable=False),
        sa.Column("action", sa.String(length=48), nullable=False),
        sa.Column("decision", sa.String(length=16), nullable=False),
        sa.Column("reason", sa.String(length=256), nullable=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("actor_owner_type", sa.String(length=16), nullable=True),
        sa.Column("actor_agent_id", sa.String(length=64), nullable=True),
        sa.Column("actor_user_id", sa.String(length=64), nullable=True),
        sa.Column("source_domain_id", sa.String(length=96), nullable=True),
        sa.Column("detail", sa.JSON(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ux_knowledge_audit_id", "knowledge_audit_event", ["audit_id"], unique=True)
    op.create_index("ix_knowledge_audit_tenant", "knowledge_audit_event", ["tenant_id"])
    op.create_index("ix_knowledge_audit_action", "knowledge_audit_event", ["action"])
    op.create_index("ix_knowledge_audit_source", "knowledge_audit_event", ["source_domain_id"])


def downgrade() -> None:
    bind = op.get_bind()
    for tbl in ("knowledge_sync_event", "knowledge_audit_event"):
        if sa.inspect(bind).has_table(tbl):
            n = bind.execute(sa.text(f"SELECT COUNT(*) FROM {tbl}")).scalar()  # noqa: S608 (fixed table names)
            if n:
                raise RuntimeError(
                    f"refusing to downgrade 0104: {n} row(s) in {tbl}; dropping it would "
                    "destroy federation lineage or the audit trail. Remove them explicitly first."
                )
    op.drop_table("knowledge_audit_event")
    op.drop_table("knowledge_sync_event")
