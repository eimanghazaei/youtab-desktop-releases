"""voice: recording consent + conversation report (Phase 3.3)

The other party on every outbound call MUST be asked for consent to
record. Their answer (DTMF 1/2, or speech yes/no) lands in
``recording_consent``; the raw gather response is preserved in
``consent_response_raw`` for forensic / dispute resolution. Whether
consent was granted or denied, every completed call gets a structured
``report_payload`` (JSON) with the transcript and a summary, persisted
in-row so the user can fetch it later via
``GET /v1/voice/calls/{id}/report``.

Revision ID: 0007_voice_call_consent
Revises: 0006_managed_numbers
Create Date: 2026-05-10
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0007_voice_call_consent"
down_revision = "0006_managed_numbers"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "voice_calls",
        sa.Column(
            "recording_consent",
            sa.String(),
            nullable=False,
            server_default="not_asked",
        ),
    )
    op.add_column(
        "voice_calls",
        sa.Column("consent_response_raw", sa.JSON(), nullable=True),
    )
    op.add_column(
        "voice_calls",
        sa.Column("consent_asked_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "voice_calls",
        sa.Column("consent_recorded_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "voice_calls",
        sa.Column("report_payload", sa.JSON(), nullable=True),
    )
    op.add_column(
        "voice_calls",
        sa.Column(
            "report_generated_at", sa.DateTime(timezone=True), nullable=True
        ),
    )


def downgrade() -> None:
    for col in (
        "report_generated_at",
        "report_payload",
        "consent_recorded_at",
        "consent_asked_at",
        "consent_response_raw",
        "recording_consent",
    ):
        op.drop_column("voice_calls", col)
