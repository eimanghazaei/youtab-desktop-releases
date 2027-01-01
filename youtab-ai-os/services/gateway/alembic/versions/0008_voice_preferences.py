"""voice: per-tenant recording on/off toggle (Phase 3.4)

Adds the ``voice_preferences`` table backing the user/company-level
``record_calls_enabled`` switch. With the toggle OFF, the platform
never records — the consent prompt is skipped entirely and every call
yields a transcript-only report.

The unique index on ``(tenant_id, user_id)`` allows at most one row per
tenant for the tenant-wide setting (user_id NULL) and at most one row
per (tenant, user) for user-level overrides.

Revision ID: 0008_voice_preferences
Revises: 0007_voice_call_consent
Create Date: 2026-05-10
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0008_voice_preferences"
down_revision = "0007_voice_call_consent"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "voice_preferences",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("user_id", sa.String(), nullable=True, index=True),
        sa.Column(
            "record_calls_enabled",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("true"),
        ),
        sa.Column("updated_by_user_id", sa.String(), nullable=True),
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
    )
    # Unique on (tenant_id, user_id) including user_id IS NULL — Postgres
    # treats NULLs as distinct by default, so we use a partial unique
    # index for the tenant-wide row and a regular composite unique for
    # the user-level row.
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_voice_pref_tenant_global "
        "ON voice_preferences (tenant_id) WHERE user_id IS NULL"
    )
    op.create_index(
        "ix_voice_preferences_tenant_user",
        "voice_preferences",
        ["tenant_id", "user_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_voice_preferences_tenant_user", table_name="voice_preferences"
    )
    op.execute("DROP INDEX IF EXISTS uq_voice_pref_tenant_global")
    op.drop_table("voice_preferences")
