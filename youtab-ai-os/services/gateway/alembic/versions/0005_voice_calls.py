"""voice: durable call state + event timeline (Phase 3)

Adds two additive tables for real telephony:

- ``voice_calls``      — one row per call *attempt* placed through any provider,
  keyed by both an internal UUID and the provider's external Call SID
  (Twilio ``CAxxx``). Carries the lifecycle the webhooks update.
- ``voice_call_events`` — append-only timeline of every state change +
  webhook fire, indexed for the call-history UI and audit forensics.

Pre-existing ``verified_phone_numbers`` and ``company_phone_numbers``
tables are untouched.

Revision ID: 0005_voice_calls
Revises: 0004_agent_idempotency
Create Date: 2026-05-10
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0005_voice_calls"
down_revision = "0004_agent_idempotency"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "voice_calls",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("user_id", sa.String(), nullable=True, index=True),
        sa.Column("agent_call_task_id", sa.String(), nullable=True, index=True),
        sa.Column("provider", sa.String(), nullable=False, server_default="simulated"),
        sa.Column("external_call_sid", sa.String(), nullable=True, index=True),
        sa.Column("direction", sa.String(), nullable=False, server_default="outbound"),
        sa.Column("from_number", sa.String(), nullable=False),
        sa.Column("to_number", sa.String(), nullable=False),
        sa.Column("display_name", sa.String(), nullable=True),
        sa.Column("voice_id", sa.String(), nullable=True),
        sa.Column("language", sa.String(), nullable=True),
        sa.Column("message", sa.Text(), nullable=True),
        sa.Column("status", sa.String(), nullable=False, server_default="initiated", index=True),
        sa.Column("duration_seconds", sa.Integer(), nullable=True),
        sa.Column("cost_micros_usd", sa.Integer(), nullable=True),
        sa.Column("recording_sid", sa.String(), nullable=True),
        sa.Column("recording_external_url", sa.String(), nullable=True),
        sa.Column("recording_url", sa.String(), nullable=True),
        sa.Column("transcription", sa.Text(), nullable=True),
        sa.Column("error_code", sa.String(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("retries", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("answered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("provenance", sa.JSON(), nullable=False),
    )
    op.create_index("ix_voice_calls_tenant_status", "voice_calls", ["tenant_id", "status"])
    op.create_index("ix_voice_calls_external_sid", "voice_calls", ["external_call_sid"])

    op.create_table(
        "voice_call_events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("call_id", sa.String(), nullable=False, index=True),
        sa.Column("tenant_id", sa.String(), nullable=False, index=True),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_table("voice_call_events")
    op.drop_index("ix_voice_calls_external_sid", table_name="voice_calls")
    op.drop_index("ix_voice_calls_tenant_status", table_name="voice_calls")
    op.drop_table("voice_calls")
