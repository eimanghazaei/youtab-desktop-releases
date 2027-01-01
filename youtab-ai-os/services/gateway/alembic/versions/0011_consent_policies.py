"""voice: production consent + jurisdiction policy layer (Phase 4.7).

Adds the audit + override fields the policy resolver needs:

``voice_preferences``:
  * ``production_safety_strict`` (bool, default false) — when true the
    tenant is locked to ``consent_mode=prompt`` regardless of any
    other preference. Operators flip this on for prod environments.
  * ``jurisdiction_override`` (text, nullable) — ISO 3166-2 alpha-2
    country code. If set, the resolver uses it instead of parsing the
    destination phone number. Useful for VoIP numbers whose country
    doesn't reflect the callee's actual jurisdiction.

``voice_calls``:
  * ``destination_country`` (text, nullable) — alpha-2 code parsed from
    ``to_number`` at placement.
  * ``jurisdiction_regime`` (text, nullable) — ``one_party`` /
    ``two_party`` / ``hybrid`` per the legal regime lookup.
  * ``effective_consent_mode`` (text, nullable) — the mode actually
    enforced for this call. Differs from the tenant's requested mode
    when an override fires.
  * ``policy_override_reason`` (text, nullable) — null when no override
    happened; otherwise ``two_party_jurisdiction`` or
    ``production_safety_strict``.

Every column is nullable / has a default so this migration is safe to
roll forward and back without disturbing existing rows.

Revision ID: 0011_consent_policies
Revises: 0010_agent_voice
Create Date: 2026-05-11
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0011_consent_policies"
down_revision = "0010_agent_voice"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "voice_preferences",
        sa.Column(
            "production_safety_strict",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )
    op.add_column(
        "voice_preferences",
        sa.Column("jurisdiction_override", sa.String(), nullable=True),
    )
    op.add_column(
        "voice_calls",
        sa.Column("destination_country", sa.String(), nullable=True),
    )
    op.add_column(
        "voice_calls",
        sa.Column("jurisdiction_regime", sa.String(), nullable=True),
    )
    op.add_column(
        "voice_calls",
        sa.Column("effective_consent_mode", sa.String(), nullable=True),
    )
    op.add_column(
        "voice_calls",
        sa.Column("policy_override_reason", sa.String(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("voice_calls", "policy_override_reason")
    op.drop_column("voice_calls", "effective_consent_mode")
    op.drop_column("voice_calls", "jurisdiction_regime")
    op.drop_column("voice_calls", "destination_country")
    op.drop_column("voice_preferences", "jurisdiction_override")
    op.drop_column("voice_preferences", "production_safety_strict")
