"""agents: created_by_user_id + one-active-per-name invariant (ADR-0067)

Two additive, reversible changes to ``agent_definitions`` for the product CRUD
surface (/v1/agents/definitions):

1. A nullable ``created_by_user_id`` — attribution only, never used in a WHERE
   clause; ``tenant_id`` remains the sole isolation key. No backfill: existing
   rows and the legacy ``/register`` control-plane path leave it NULL.

2. A partial UNIQUE index ``uq_agent_definitions_active_name`` on
   ``(tenant_id, name) WHERE active`` — the database-level guarantee that at
   most one version of a name is active per tenant at a time. Different tenants
   may share a name, and any number of *inactive* historical versions may share
   ``(tenant_id, name)``; only the active slot is unique. This closes a
   create/create race where two concurrent same-(tenant, name) creates could
   otherwise both remain active.

The upgrade FAILS CLOSED if the invariant is already violated: it refuses to
build the index (and does not silently deactivate, delete, merge or pick a
winner) so an operator can apply an explicit, separately-authorized remediation
first. Revision-only metadata; the #567 AgentDefinition subsystem is otherwise
untouched.

Revision ID: 0111_agent_definition_created_by
Revises: 0110_learning_adoption_authority
Create Date: 2026-08-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0111_agent_definition_created_by"
down_revision = "0110_learning_adoption_authority"
branch_labels = None
depends_on = None

_ACTIVE_NAME_INDEX = "uq_agent_definitions_active_name"


def upgrade() -> None:
    op.add_column(
        "agent_definitions",
        sa.Column("created_by_user_id", sa.String(), nullable=True),
    )

    # Fail closed if the one-active-per-name invariant is already violated. We do
    # NOT choose a winner or deactivate rows here: remediation is a separate,
    # explicitly-authorized decision. A clear error beats a raw index-build
    # failure and beats silently mutating production rows.
    bind = op.get_bind()
    duplicates = bind.execute(
        sa.text(
            "SELECT tenant_id, name, COUNT(*) AS n FROM agent_definitions "
            "WHERE active GROUP BY tenant_id, name HAVING COUNT(*) > 1"
        )
    ).fetchall()
    if duplicates:
        raise RuntimeError(
            "cannot enforce one active definition per (tenant_id, name): "
            f"{len(duplicates)} name(s) already have multiple active versions. "
            "Remediate (deactivate all but one per name) under an explicit, "
            "authorized policy before applying 0111."
        )

    op.create_index(
        _ACTIVE_NAME_INDEX,
        "agent_definitions",
        ["tenant_id", "name"],
        unique=True,
        postgresql_where=sa.text("active"),
        sqlite_where=sa.text("active"),
    )


def downgrade() -> None:
    op.drop_index(_ACTIVE_NAME_INDEX, table_name="agent_definitions")
    op.drop_column("agent_definitions", "created_by_user_id")
