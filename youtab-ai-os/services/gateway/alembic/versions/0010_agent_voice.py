"""agents: add ``voice`` column to ``agent_definitions`` (Phase 4.6.1).

The OpenAI Realtime engine speaks in one of eight preset voices
(``alloy``, ``ash``, ``ballad``, ``coral``, ``echo``, ``sage``,
``shimmer``, ``verse``). Phase 4.6 hardcoded a single voice via the
``OPENAI_REALTIME_VOICE`` env var; Phase 4.6.1 makes the choice
tenant-level so each agent can have its own persona-aligned voice.

The column is nullable. NULL means "fall back to ``OPENAI_REALTIME_VOICE``
env var or the engine default (``alloy``)" — so existing deployments
that haven't seeded an agent yet keep working without configuration.

Revision ID: 0010_agent_voice
Revises: 0009_consent_mode
Create Date: 2026-05-11
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0010_agent_voice"
down_revision = "0009_consent_mode"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "agent_definitions",
        sa.Column("voice", sa.String(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("agent_definitions", "voice")
