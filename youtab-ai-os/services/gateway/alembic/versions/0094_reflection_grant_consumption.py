"""Add durable single-consumption ledger for reflection continuations.

Revision ID: 0094_reflection_grant_consumption
Revises: 0093_agent_continuation_queue
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0094_reflection_grant_consumption"
down_revision = "0093_agent_continuation_queue"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # The canonical revision id is 33 characters.  Alembic creates
    # version_num as VARCHAR(32), and records this revision only after the
    # migration body succeeds, so widen it before any DDL/effects below.
    op.alter_column(
        "alembic_version",
        "version_num",
        existing_type=sa.String(length=32),
        type_=sa.String(length=64),
        existing_nullable=False,
    )
    op.create_table(
        "memory_reflection_grant_consumptions",
        sa.Column("cursor_digest", sa.String(length=64), primary_key=True),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=True),
        sa.Column("workspace_id", sa.String(length=128), nullable=True),
        sa.Column("authorization_id", sa.String(length=128), nullable=False),
        sa.Column("request_digest", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("execution_phase", sa.String(length=32), nullable=False),
        sa.Column("execution_owner", sa.String(length=64), nullable=False),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "heartbeat_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("provider_checkpoint", sa.JSON(), nullable=True),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("failure_code", sa.String(length=128), nullable=True),
        sa.Column(
            "claimed_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('processing','completed','failed')",
            name="ck_memory_reflection_grant_consumption_status",
        ),
        sa.CheckConstraint(
            "execution_phase IN "
            "('claimed','provider_started','provider_completed','effect_committed')",
            name="ck_memory_reflection_grant_consumption_phase",
        ),
        sa.CheckConstraint(
            "(status = 'processing' AND result IS NULL AND failure_code IS NULL "
            "AND completed_at IS NULL AND lease_expires_at IS NOT NULL "
            "AND ((execution_phase IN ('claimed','provider_started') "
            "AND provider_checkpoint IS NULL) OR "
            "(execution_phase = 'provider_completed' AND provider_checkpoint IS NOT NULL))) OR "
            "(status = 'completed' AND result IS NOT NULL AND failure_code IS NULL "
            "AND completed_at IS NOT NULL AND lease_expires_at IS NULL "
            "AND execution_phase = 'effect_committed' AND provider_checkpoint IS NOT NULL) OR "
            "(status = 'failed' AND result IS NULL AND failure_code IS NOT NULL "
            "AND completed_at IS NOT NULL AND lease_expires_at IS NULL)",
            name="ck_memory_reflection_grant_consumption_shape",
        ),
    )
    op.create_index(
        "ix_memory_reflection_grant_consumptions_user_id",
        "memory_reflection_grant_consumptions",
        ["user_id"],
    )
    op.create_index(
        "ix_memory_reflection_grant_consumptions_workspace_id",
        "memory_reflection_grant_consumptions",
        ["workspace_id"],
    )
    op.create_index(
        "ix_memory_reflection_grant_consumptions_tenant_id",
        "memory_reflection_grant_consumptions",
        ["tenant_id"],
    )
    op.create_index(
        "ix_memory_reflection_grant_consumptions_authorization_id",
        "memory_reflection_grant_consumptions",
        ["authorization_id"],
    )


def downgrade() -> None:
    bind = op.get_bind()
    retained = int(
        bind.execute(
            sa.text("SELECT count(*) FROM memory_reflection_grant_consumptions")
        ).scalar_one()
    )
    if retained:
        raise RuntimeError(
            "0094 downgrade refused: retained reflection grant consumption evidence "
            "prevents replay after rollback"
        )
    op.drop_index(
        "ix_memory_reflection_grant_consumptions_workspace_id",
        table_name="memory_reflection_grant_consumptions",
    )
    op.drop_index(
        "ix_memory_reflection_grant_consumptions_user_id",
        table_name="memory_reflection_grant_consumptions",
    )
    op.drop_index(
        "ix_memory_reflection_grant_consumptions_authorization_id",
        table_name="memory_reflection_grant_consumptions",
    )
    op.drop_index(
        "ix_memory_reflection_grant_consumptions_tenant_id",
        table_name="memory_reflection_grant_consumptions",
    )
    op.drop_table("memory_reflection_grant_consumptions")
    # Do not shrink version_num here. Alembic writes the 33-character current
    # revision to its down_revision only after downgrade() returns; shrinking
    # inside this transaction would fail before that bookkeeping can happen.
