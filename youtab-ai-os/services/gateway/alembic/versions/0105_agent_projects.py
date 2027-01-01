"""agents: persistent Agent Workspace projects (agent_projects)

Adds the ``agent_projects`` table backing /v1/projects — an owner-scoped
grouping of Sessions/files/runs. Minimal, no server-side defaults, so the ORM
(app/agents/project_models.py) matches this migration exactly.

Re-chained onto the current single head (0104_knowledge_federation) after
origin/main advanced with WP-13 (LightRAG knowledge fabric); the classification
lives in app/ops/db_acl_policy.APPLICATION_TABLES (standard runtime CRUD,
app-layer tenant+owner scoping — not a memory_* table, so no RLS disposition
applies).

Revision ID: 0105_agent_projects
Revises: 0104_knowledge_federation
Create Date: 2026-08-24
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0105_agent_projects"
down_revision = "0104_knowledge_federation"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_projects",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("description", sa.String(), nullable=True),
        sa.Column("archived", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        # The composite key is the database authority used by Session's
        # owner-scoped FK.  A globally unique id alone cannot prove that a
        # caller-supplied tenant/user pair owns the referenced Project.
        sa.UniqueConstraint(
            "id", "tenant_id", "owner_user_id", name="uq_agent_projects_owner_scope"
        ),
    )
    op.create_index(
        "ix_agent_projects_tenant_owner",
        "agent_projects",
        ["tenant_id", "owner_user_id"],
    )


def downgrade() -> None:
    # PostgreSQL refuses this drop while Sessions still reference Projects.
    # That is intentional: downgrade must not erase the only grouping history.
    op.drop_index("ix_agent_projects_tenant_owner", table_name="agent_projects")
    op.drop_table("agent_projects")
