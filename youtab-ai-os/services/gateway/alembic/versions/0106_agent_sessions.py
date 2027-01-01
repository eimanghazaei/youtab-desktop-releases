"""agents: persistent Agent Workspace sessions (agent_sessions)

Adds the ``agent_sessions`` table backing /v1/sessions — an owner-scoped working
thread that groups an Agent's runs and may belong to a Project. Minimal, no
server-side defaults, so the ORM (app/agents/session_models.py) matches this
migration exactly (no ``alembic check`` drift). Classified in
app/ops/db_acl_policy.APPLICATION_TABLES (standard runtime CRUD, app-layer
tenant+owner scoping — not a memory_* table, so no RLS disposition applies).

Revision ID: 0106_agent_sessions
Revises: 0105_agent_projects
Create Date: 2026-08-24
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0106_agent_sessions"
down_revision = "0105_agent_projects"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_sessions",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("project_id", sa.String(), nullable=True),
        sa.Column("title", sa.String(), nullable=True),
        sa.Column("archived", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["project_id", "tenant_id", "owner_user_id"],
            [
                "agent_projects.id",
                "agent_projects.tenant_id",
                "agent_projects.owner_user_id",
            ],
            name="fk_agent_sessions_owned_project",
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint(
            "id", "tenant_id", "owner_user_id", name="uq_agent_sessions_owner_scope"
        ),
    )
    op.create_index(
        "ix_agent_sessions_tenant_owner",
        "agent_sessions",
        ["tenant_id", "owner_user_id"],
    )
    op.create_index(
        "ix_agent_sessions_tenant_project",
        "agent_sessions",
        ["tenant_id", "project_id"],
    )


def downgrade() -> None:
    # 0108 must be downgraded first.  Its FK deliberately prevents removing a
    # Session that is still the sole durable owner of run association history.
    op.drop_index("ix_agent_sessions_tenant_project", table_name="agent_sessions")
    op.drop_index("ix_agent_sessions_tenant_owner", table_name="agent_sessions")
    op.drop_table("agent_sessions")
