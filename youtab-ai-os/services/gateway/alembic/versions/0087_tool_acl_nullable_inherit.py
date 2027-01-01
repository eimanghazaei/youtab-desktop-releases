"""Make agent_definitions.tool_acl nullable — NULL is inherit, not deny-all.

Revision ID: 0087_tool_acl_nullable_inherit
Revises: 0086_embedding_identity

ADR-0047 nullable/backfill correction, run **before** the dormant tool
registry is activated by the production Tool Executor.

The ``tool_acl`` column was ``NOT NULL DEFAULT []`` and the field was
inert — nothing consulted it — so every row that never set a tool ACL
carries an empty ``[]`` that meant "no intent". Once the executor goes
live an empty allow-list means *deny-all*. The ``planner`` phone-call
agent is exactly such a row, so leaving the data as-is would silently
deny the phone agent every tool.

This migration makes the column nullable and rewrites those historical
inert ``[]`` values to SQL ``NULL`` = "unconfigured / inherit", distinct
from an *intentional* empty allow-list (which, post-activation, a caller
may set to mean deny-all). The application code stops coercing
``None → []`` at the same time (registry.py / routes.py).

Chain note: this ``0072`` chains off ``0071_youtab_chat_ep0_flag``, the
live Alembic head on ``main`` at port time, so it sits as a single
migration directly above head and resolves on a branch cut from ``main``
(single-head — passes the head guard). If several migrations land
together the integration owner re-linearizes the number. The PG
upgrade/downgrade here is proven against a real PostgreSQL in
``tests/tool_executor/test_tool_acl_migration.py`` (skipped without
``TOOLX_PG_URL``; the migration-graph/schema proofs run on CI).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0087_tool_acl_nullable_inherit"
down_revision = "0086_embedding_identity"
branch_labels = None
depends_on = None


_TABLE = "agent_definitions"
_COLUMN = "tool_acl"


def upgrade() -> None:
    # 1. Make the column nullable so NULL (inherit) and [] (deny-all) are
    #    distinguishable at the schema level.
    op.alter_column(
        _TABLE,
        _COLUMN,
        existing_type=sa.JSON(),
        nullable=True,
        existing_nullable=False,
    )
    # 2. Backfill: historical inert empty arrays become NULL/inherit. The
    #    jsonb cast normalizes any whitespace so '[ ]' and '[]' both match.
    op.execute(
        sa.text(
            f"UPDATE {_TABLE} SET {_COLUMN} = NULL "
            f"WHERE {_COLUMN} IS NOT NULL AND {_COLUMN}::jsonb = '[]'::jsonb"
        )
    )


def downgrade() -> None:
    # Reverse the pair. Pre-0072 the column was NOT NULL, so every NULL
    # (inherit) collapses back to [] — restoring the exact prior state in
    # which inherit and empty-allow-list were indistinguishable.
    op.execute(sa.text(f"UPDATE {_TABLE} SET {_COLUMN} = '[]'::json WHERE {_COLUMN} IS NULL"))
    op.alter_column(
        _TABLE,
        _COLUMN,
        existing_type=sa.JSON(),
        nullable=False,
        existing_nullable=True,
    )
