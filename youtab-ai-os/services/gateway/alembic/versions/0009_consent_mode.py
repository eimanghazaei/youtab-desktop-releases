"""voice: per-tenant consent_mode (Phase 4.5)

Adds ``consent_mode`` to ``voice_preferences``:

- ``prompt`` (default; current Phase 3.3 behaviour): ``<Gather>`` asks the
  callee for explicit consent before any recording or streaming.
- ``bypass``: skip the consent prompt entirely. The call opens directly
  into the configured ``STREAMING_MODE`` path. Recording (Twilio's
  ``<Record>``) only happens when both ``STREAMING_MODE=record`` AND the
  tenant's ``record_calls_enabled`` toggle is on. With
  ``STREAMING_MODE=stream`` we just open the WebSocket — transcript via
  Deepgram lands in memory, no audio file is captured.
- ``disabled``: skip the consent prompt AND force ``recording_consent``
  to ``disabled_by_policy`` regardless of ``record_calls_enabled``.
  Transcript-only via Deepgram (if streaming) or no transcript at all.

Operators choosing ``bypass`` or ``disabled`` take responsibility for the
legal regime of the call's jurisdiction. Two-party-consent rules in
places like California, Florida, and most of the EU still apply even
when our system doesn't ask — this column reflects what the *platform*
will do, not what the *law* permits.

Revision ID: 0009_consent_mode
Revises: 0008_voice_preferences
Create Date: 2026-05-11
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0009_consent_mode"
down_revision = "0008_voice_preferences"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "voice_preferences",
        sa.Column(
            "consent_mode",
            sa.String(),
            nullable=False,
            server_default="prompt",
        ),
    )


def downgrade() -> None:
    op.drop_column("voice_preferences", "consent_mode")
