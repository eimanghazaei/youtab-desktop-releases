"""shared durable enforcement counters for multi-worker execution

Revision ID: 0088_shared_durable_enforcement
Revises: 0087_tool_acl_nullable_inherit

Backs ADR-0046: the rate limit and the voice daily spend caps move off
process-local memory into one shared counter row per
``(scope, resource_key, window_key)`` so that raising the Uvicorn worker count
cannot multiply a ceiling. The primary key doubles as the conflict target for
the atomic ``INSERT … ON CONFLICT DO UPDATE`` the enforcement path uses.

Migration numbering
-------------------
This revision sits directly above the live ``main`` head
``0072_durable_agent_goal_runs`` (single-head; passes the migration-head guard).
Tests do not depend on the Alembic chain resolving — the schema under test is
built from the ORM model (``SharedEnforcementCounter.__table__.create`` /
``Base.metadata.create_all``) — so the behavioural proofs stand independently of
the graph, and the PG upgrade/downgrade proof runs the ``upgrade``/``downgrade``
functions directly through a bound Alembic ``Operations`` context on CI.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0088_shared_durable_enforcement"
down_revision = "0087_tool_acl_nullable_inherit"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "shared_enforcement_counters",
        sa.Column("scope", sa.String(64), nullable=False),
        sa.Column("resource_key", sa.String(320), nullable=False),
        sa.Column("window_key", sa.String(64), nullable=False),
        sa.Column("counter", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("limit_snapshot", sa.BigInteger(), nullable=True),
        sa.Column("window_started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        # The composite key is the shared row identity AND the ON CONFLICT target
        # the atomic conditional increment relies on.
        sa.PrimaryKeyConstraint(
            "scope", "resource_key", "window_key", name="pk_shared_enforcement_counters"
        ),
        # A counter never goes negative: release clamps at zero and consume only
        # ever adds. Enforced at the database so a stray write fails closed.
        sa.CheckConstraint("counter >= 0", name="ck_shared_enforcement_counters_nonneg"),
    )
    op.create_index(
        "ix_shared_enforcement_counters_expiry",
        "shared_enforcement_counters",
        ["expires_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_shared_enforcement_counters_expiry",
        table_name="shared_enforcement_counters",
    )
    op.drop_table("shared_enforcement_counters")
