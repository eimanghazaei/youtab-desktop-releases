"""agents: Session <-> engine-run association (agent_session_runs)

The Youtab Agent Runtime engine owns runs; this gateway-owned mapping records
which engine ``run_id`` was created inside which Agent Workspace Session, so a
Session can list its runs and the association survives reload/reopen. Minimal,
no server-side defaults (ORM matches exactly). Classified in
app/ops/db_acl_policy.APPLICATION_TABLES (standard runtime CRUD; app-layer A01
scoping — not a memory_* table).

Revision ID: 0108_agent_session_runs
Revises: 0107_agent_run_session_id
Create Date: 2026-08-24
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0108_agent_session_runs"
down_revision = "0107_agent_run_session_id"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_session_runs",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("run_id", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["session_id", "tenant_id", "user_id"],
            [
                "agent_sessions.id",
                "agent_sessions.tenant_id",
                "agent_sessions.owner_user_id",
            ],
            name="fk_agent_session_runs_owned_session",
            ondelete="RESTRICT",
        ),
        # An engine run has one authoritative Session association.  Tenant-wide
        # uniqueness also prevents the same engine run being relinked to a
        # different user in the tenant.
        sa.UniqueConstraint("tenant_id", "run_id", name="uq_agent_session_runs_run"),
    )
    op.create_index(
        "ix_agent_session_runs_session",
        "agent_session_runs",
        ["tenant_id", "user_id", "session_id"],
    )
    op.create_index(
        "ix_agent_session_runs_run",
        "agent_session_runs",
        ["tenant_id", "run_id"],
    )


def downgrade() -> None:
    # Dropping this table discards association history.  Require an explicit
    # empty table instead of silently erasing the only durable copy.
    bind = op.get_bind()
    count = bind.execute(sa.text("SELECT count(*) FROM agent_session_runs")).scalar_one()
    if count:
        raise RuntimeError(
            "refusing to downgrade 0108: agent_session_runs contains durable history"
        )
    op.drop_index("ix_agent_session_runs_run", table_name="agent_session_runs")
    op.drop_index("ix_agent_session_runs_session", table_name="agent_session_runs")
    op.drop_table("agent_session_runs")
