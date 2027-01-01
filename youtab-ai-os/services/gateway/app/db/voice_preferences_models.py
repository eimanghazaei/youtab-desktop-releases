"""Per-tenant voice preferences.

A small but high-leverage table: it lets a user / company globally turn
recording off, regardless of what the callee answers in the consent
prompt. With ``record_calls_enabled=False`` the platform NEVER records,
even on calls where the callee would otherwise have agreed. This is the
policy / kill-switch layer above the per-call consent flow in
``app/voice/consent.py``.

Future fields (Phase 5+):
- ``transcribe_calls_enabled`` — separate toggle for transcription
- ``retention_days`` — per-tenant override of the default retention policy
- ``recording_consent_language`` — force a specific consent prompt language
"""
from __future__ import annotations

from sqlalchemy import Boolean, Column, DateTime, Index, String, false, func

from app.db.database import Base


class VoicePreference(Base):
    __tablename__ = "voice_preferences"

    id = Column(String, primary_key=True)
    tenant_id = Column(String, nullable=False, index=True)
    # Optional user-level override; NULL means "applies to the whole tenant".
    user_id = Column(String, nullable=True, index=True)

    record_calls_enabled = Column(Boolean, nullable=False, default=True)
    # Phase 4.5 — see migration 0009_consent_mode. Three values:
    #   'prompt'   — default; play <Gather> consent prompt before recording/streaming
    #   'bypass'   — skip prompt, open straight into STREAMING_MODE path
    #   'disabled' — skip prompt + force no recording (transcript-only)
    consent_mode = Column(String, nullable=False, default="prompt")

    # Phase 4.7 — see migration 0011_consent_policies.
    # When ``production_safety_strict`` is True, ``consent_mode=bypass``
    # is coerced to ``prompt`` by the policy resolver. Optional
    # ``jurisdiction_override`` lets operators force a country code that
    # differs from what the destination phone number parses to.
    production_safety_strict = Column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    jurisdiction_override = Column(String, nullable=True)

    updated_by_user_id = Column(String, nullable=True)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        # Each (tenant, user) pair has at most one row. Tenant-level rows
        # have user_id IS NULL. The unique partial index in the migration
        # enforces uniqueness in the user_id-IS-NULL case (one row per
        # tenant); the non-null case is handled by an ordinary unique
        # constraint.
        Index(
            "ix_voice_preferences_tenant_user",
            "tenant_id",
            "user_id",
            unique=True,
        ),
    )
