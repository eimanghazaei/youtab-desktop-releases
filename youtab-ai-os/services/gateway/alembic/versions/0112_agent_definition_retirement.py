"""agents: durable name-scoped retirement tombstone (ADR-0067)

Adds ``agent_definition_retirement`` — the durable tombstone for a retired
``(tenant_id, normalized_name)``. A row means a tenant admin retired the name; it
survives even when no version rows remain, and only an explicit tenant-admin
revive clears it. ``normalized_name`` is the whitespace-collapsed, 200-capped,
casefolded name, so casing/whitespace variants cannot bypass retirement.

Additive and reversible. Combined with the ``uq_agent_definitions_active_name``
partial unique index (0111) as defence in depth and a per-identity advisory lock
in the service, this makes retirement name-scoped and durable against concurrent
create/retire/revive.

Revision ID: 0112_agent_definition_retirement
Revises: 0111_agent_definition_created_by
Create Date: 2026-08-29
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0112_agent_definition_retirement"
down_revision = "0111_agent_definition_created_by"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_definition_retirement",
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("normalized_name", sa.String(), nullable=False),
        sa.Column(
            "retired_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("retired_by_user_id", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint(
            "tenant_id", "normalized_name", name="pk_agent_definition_retirement"
        ),
    )


def downgrade() -> None:
    op.drop_table("agent_definition_retirement")
