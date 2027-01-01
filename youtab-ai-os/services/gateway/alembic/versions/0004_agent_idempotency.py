"""agents: idempotency keys for POST /v1/agents/run (Phase 2.2)

Adds the ``agent_run_idempotency`` table backing the Stripe-style
``Idempotency-Key`` flow. ``(tenant_id, key)`` is the composite primary
key; rows older than the soft TTL (24h, enforced in code, not DB) are
eligible for the forgetting sweep but are not pruned synchronously.

Revision ID: 0004_agent_idempotency
Revises: 0003_agent_runtime
Create Date: 2026-05-10
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0004_agent_idempotency"
down_revision = "0003_agent_runtime"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_run_idempotency",
        sa.Column("tenant_id", sa.String(), primary_key=True),
        sa.Column("key", sa.String(), primary_key=True),
        sa.Column("run_id", sa.String(), nullable=False, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_agent_run_idempotency_created",
        "agent_run_idempotency",
        ["created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_agent_run_idempotency_created", table_name="agent_run_idempotency"
    )
    op.drop_table("agent_run_idempotency")
