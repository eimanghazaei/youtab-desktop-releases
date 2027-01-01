"""voice: managed-number pool + assignments (Phase 3.2)

Adds the Youtab-managed phone number tier alongside the existing
``verified_phone_numbers`` (own-number) flow. Operators populate
``managed_phone_numbers`` with provisioned Twilio numbers; subscribers
on a managed-numbers plan receive an assignment row that points at one
of those rows.

Revision ID: 0006_managed_numbers
Revises: 0005_voice_calls
Create Date: 2026-05-10
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0006_managed_numbers"
down_revision = "0005_voice_calls"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "managed_phone_numbers",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("phone_number", sa.String(), nullable=False, unique=True, index=True),
        sa.Column("country_code", sa.String(), nullable=False, index=True),
        sa.Column("capabilities", sa.JSON(), nullable=False),
        sa.Column("pool", sa.String(), nullable=False, server_default="default"),
        sa.Column("provider", sa.String(), nullable=False, server_default="twilio"),
        sa.Column("external_number_id", sa.String(), nullable=True),
        sa.Column("status", sa.String(), nullable=False, server_default="available", index=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_managed_phone_numbers_status_pool",
        "managed_phone_numbers",
        ["status", "pool"],
    )

    op.create_table(
        "managed_number_assignments",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "managed_number_id",
            sa.String(),
            sa.ForeignKey("managed_phone_numbers.id"),
            nullable=False,
            index=True,
        ),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("user_id", sa.String(), nullable=True, index=True),
        sa.Column("plan_code", sa.String(), nullable=False),
        sa.Column("display_name", sa.String(), nullable=True),
        sa.Column(
            "assigned_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("released_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("release_reason", sa.String(), nullable=True),
    )
    # Only one active assignment per managed number at a time.
    # Implemented as a partial unique index — Postgres-only — so the
    # migration short-circuits gracefully if it already exists.
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS "
        "uq_managed_number_assignments_active_per_number "
        "ON managed_number_assignments (managed_number_id) "
        "WHERE released_at IS NULL"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS uq_managed_number_assignments_active_per_number")
    op.drop_table("managed_number_assignments")
    op.drop_index(
        "ix_managed_phone_numbers_status_pool", table_name="managed_phone_numbers"
    )
    op.drop_table("managed_phone_numbers")
