from datetime import datetime

from app.db.database import Base
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    func,
)


class VerifiedPhoneNumber(Base):
    """Customer-owned phone number that proved ownership via Twilio Verify.

    Phase 5 adds the OTP lifecycle (start → check → approved/expired/denied)
    and rate-limit telemetry. The legacy ``verified`` boolean is kept as a
    derived view: ``verified=True`` iff ``verification_status='verified'``.
    """

    __tablename__ = "verified_phone_numbers"

    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, index=True)
    user_id = Column(String, index=True)
    phone_number = Column(String, nullable=False, index=True)
    display_name = Column(String, nullable=True)
    verified = Column(Boolean, default=False)
    default_for_user = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Phase 5: Twilio Verify lifecycle.
    # 'pending' | 'verified' | 'expired' | 'denied' | 'max_attempts'
    verification_status = Column(
        String, nullable=False, default="pending", server_default="pending"
    )
    verification_channel = Column(String, nullable=True)  # 'sms' | 'call' | 'whatsapp'
    verification_service_sid = Column(String, nullable=True)
    verification_request_sid = Column(String, nullable=True)
    verification_started_at = Column(DateTime, nullable=True)
    verification_completed_at = Column(DateTime, nullable=True)
    verification_attempts = Column(Integer, nullable=False, default=0)
    last_verification_attempt_at = Column(DateTime, nullable=True)
    country_code = Column(String(2), nullable=True)  # ISO 3166-1 alpha-2


class CompanyPhoneNumber(Base):
    __tablename__ = "company_phone_numbers"

    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, index=True)
    phone_number = Column(String, nullable=False, index=True)
    display_name = Column(String, nullable=True)
    provider = Column(String, default="twilio")
    external_number_id = Column(String, nullable=True)
    active = Column(Boolean, default=True)
    default_for_org = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


# ---------------------------------------------------------------------------
# Phase 3 — durable call state
# ---------------------------------------------------------------------------


class VoiceCall(Base):
    """One row per *call attempt* placed through any voice provider.

    Distinct from ``AgentCallTask`` which represents a scheduled intent. A
    task may produce exactly one billable call attempt; retries and follow-ups
    require a new task so claim authorization and idempotency remain auditable.
    A ``VoiceCall`` is keyed by the provider's external Call SID (Twilio's
    ``CAxxxx``) and carries the durable lifecycle the webhooks update.
    """

    __tablename__ = "voice_calls"

    id = Column(String, primary_key=True)  # internal UUID
    tenant_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)
    agent_call_task_id = Column(String, nullable=True, index=True)
    idempotency_key = Column(String(128), nullable=True)

    provider = Column(String, nullable=False, default="simulated")  # twilio | simulated | sip
    external_call_sid = Column(String, nullable=True, index=True)  # Twilio "CAxxx"
    direction = Column(String, nullable=False, default="outbound")  # outbound | inbound (later)

    from_number = Column(String, nullable=False)
    to_number = Column(String, nullable=False)
    display_name = Column(String, nullable=True)
    voice_id = Column(String, nullable=True)
    language = Column(String, nullable=True)
    message = Column(Text, nullable=True)  # what we intend to say
    #: The user's brief for THIS call — what it is for, what to ask, how
    #: to answer what the other side asks back. Appended to the agent
    #: persona, never replacing it. NULL = no brief was written.
    call_instructions = Column(Text, nullable=True)

    # Lifecycle. Mirrors Twilio's status enum where applicable:
    # queued | initiated | ringing | in-progress | completed | busy | failed |
    # no-answer | cancelled | error
    status = Column(String, nullable=False, default="initiated", index=True)

    duration_seconds = Column(Integer, nullable=True)
    # Cost in micro-USD (1e-6 USD) so we can compare prices across providers
    # without floating-point drift; UI converts on display.
    cost_micros_usd = Column(Integer, nullable=True)

    recording_sid = Column(String, nullable=True)
    recording_external_url = Column(String, nullable=True)  # provider-hosted URL
    recording_url = Column(String, nullable=True)  # our MinIO mirror
    transcription = Column(Text, nullable=True)

    error_code = Column(String, nullable=True)
    error_message = Column(Text, nullable=True)
    retries = Column(Integer, default=0, nullable=False)

    started_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    answered_at = Column(DateTime(timezone=True), nullable=True)
    ended_at = Column(DateTime(timezone=True), nullable=True)

    # ----- Recording consent + conversation report (Phase 3.3) -----
    # 'not_asked' | 'pending' | 'granted' | 'denied' | 'ambiguous'
    recording_consent = Column(String, nullable=False, default="not_asked")
    consent_response_raw = Column(JSON, nullable=True)
    consent_asked_at = Column(DateTime(timezone=True), nullable=True)
    consent_recorded_at = Column(DateTime(timezone=True), nullable=True)
    report_payload = Column(JSON, nullable=True)
    report_generated_at = Column(DateTime(timezone=True), nullable=True)

    provenance = Column(JSON, default=dict, nullable=False)

    # ----- Production consent policy (Phase 4.7) -----
    destination_country = Column(String, nullable=True)
    jurisdiction_regime = Column(String, nullable=True)
    effective_consent_mode = Column(String, nullable=True)
    policy_override_reason = Column(String, nullable=True)

    __table_args__ = (
        Index("ix_voice_calls_tenant_status", "tenant_id", "status"),
        Index("ix_voice_calls_external_sid", "external_call_sid"),
        Index(
            "uq_voice_calls_agent_call_task_id",
            "agent_call_task_id",
            unique=True,
        ),
        Index(
            "uq_voice_calls_tenant_idempotency_key",
            "tenant_id",
            "idempotency_key",
            unique=True,
        ),
    )


class VoiceCallEvent(Base):
    """Append-only timeline of every state change + webhook for a call.

    Powers the audit log (OWASP A09) and the call-history UI (Phase 7).
    Distinct from ``memory_audit`` because telephony events are high-volume
    and we want them indexed separately.
    """

    __tablename__ = "voice_call_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    call_id = Column(String, nullable=False, index=True)
    tenant_id = Column(String, nullable=False, index=True)
    kind = Column(String, nullable=False)
    # 'status_change' | 'webhook' | 'recording_ready' | 'transcription_ready'
    # | 'twiml_fetch' | 'realtime_first_audio_latency'
    # | 'realtime_turn_latency' | 'error' | 'audit'
    payload = Column(JSON, default=dict, nullable=False)
    occurred_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class PhoneVerificationAttempt(Base):
    """Append-only audit log + rate-limit source for Phase 5 OTP flow.

    Every ``start`` and ``check`` request lands here. Service layer uses
    this table to enforce:
      - max 3 ``start`` requests per number per hour
      - max 5 ``check_failure`` per ``verification_request_sid``
    """

    __tablename__ = "phone_verification_attempts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    org_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)
    phone_number = Column(String, nullable=False, index=True)
    kind = Column(String, nullable=False)
    # 'start' | 'check_success' | 'check_failure' | 'expired' | 'denied'
    channel = Column(String, nullable=True)
    verification_request_sid = Column(String, nullable=True)
    error_code = Column(String, nullable=True)
    error_message = Column(Text, nullable=True)
    ip_address = Column(String, nullable=True)
    user_agent = Column(String, nullable=True)
    request_id = Column(String, nullable=True)
    occurred_at = Column(DateTime, default=datetime.utcnow, nullable=False)
