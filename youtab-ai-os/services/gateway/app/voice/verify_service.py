"""Phone-number / recipient verification service (Phase 5 + 5.A).

Sits between the HTTP routes and the verification channel abstraction
introduced in Phase 5.A. Owns:

- Rate limiting (anti-fraud, anti-abuse).
- DB lifecycle of ``verified_phone_numbers`` rows.
- Append-only audit log via ``phone_verification_attempts``.
- Country-code derivation from E.164 prefix.

The provider plumbing (Twilio Verify v2 in Phase 5) lives in
:mod:`app.voice.verification.channels.sms_twilio`. Routing across
channels and providers (5.B / 5.C / 5.D) happens through
:func:`app.voice.verification.get_channel`. The service itself stays
provider-agnostic.

Rate limits (env-tunable):
- ``MAX_STARTS_PER_NUMBER_HOUR``  — per-number-per-hour OTP issuance.
- ``MAX_STARTS_PER_USER_HOUR``    — per-user-per-hour, anti-spam.
- ``MAX_CHECK_FAILURES``          — failed code attempts per verification
                                    before we mark the row 'max_attempts'.

The service is intentionally tenant-scoped: every operation requires
``org_id`` and (optionally) ``user_id``. Cross-tenant lookups are
impossible by construction.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from app.db.voice_models import PhoneVerificationAttempt, VerifiedPhoneNumber
from app.security.effect_kill_switch import bind_communication_effect_session
from app.voice.jurisdictions import country_from_e164
from app.voice.verification import (
    ChannelConfigError,
    ChannelError,
    get_channel,
)
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


MAX_STARTS_PER_NUMBER_HOUR = int(os.getenv("VERIFY_MAX_STARTS_PER_NUMBER_HOUR", "3"))
MAX_STARTS_PER_USER_HOUR = int(os.getenv("VERIFY_MAX_STARTS_PER_USER_HOUR", "10"))
MAX_CHECK_FAILURES = int(os.getenv("VERIFY_MAX_CHECK_FAILURES", "5"))
DEFAULT_OTP_TTL_MINUTES = int(os.getenv("VERIFY_OTP_TTL_MINUTES", "10"))


class RateLimited(RuntimeError):
    """Raised when an op exceeds the configured rate limit. ``retry_after``
    is in seconds (UI shows a countdown)."""

    def __init__(self, code: str, retry_after_seconds: int):
        self.code = code
        self.retry_after = retry_after_seconds
        super().__init__(code)


class VerificationNotFound(ValueError):
    pass


class VerificationAlreadyApproved(ValueError):
    pass


# Backward-compat re-exports — Phase 5 routes still ``except VerifyServiceError``.
from app.voice.verify_client import (  # noqa: E402, F401  (deliberate re-export)
    VerifyConfigurationError,
    VerifyServiceError,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _record_attempt(
    db: Session,
    *,
    org_id: str,
    user_id: str | None,
    phone_number: str,
    kind: str,
    channel: str | None = None,
    verification_request_sid: str | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    ip_address: str | None = None,
    user_agent: str | None = None,
    request_id: str | None = None,
) -> None:
    """Append one row to the audit/rate-limit table. Best-effort; never
    raises (an audit-log write failure must not break the user op)."""
    try:
        db.add(
            PhoneVerificationAttempt(
                org_id=org_id,
                user_id=user_id,
                phone_number=phone_number,
                kind=kind,
                channel=channel,
                verification_request_sid=verification_request_sid,
                error_code=error_code,
                error_message=(error_message or "")[:1000] or None,
                ip_address=(ip_address or "")[:255] or None,
                user_agent=(user_agent or "")[:512] or None,
                request_id=request_id,
            )
        )
        db.commit()
    except Exception as exc:  # noqa: BLE001
        log.warning("phone-verify attempt write failed kind=%s: %s", kind, exc)
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            pass


def _check_rate_limits(db: Session, *, org_id: str, user_id: str | None, phone_number: str) -> None:
    """Raise :class:`RateLimited` if the start request would exceed limits."""
    window_start = _now() - timedelta(hours=1)

    per_number = (
        db.query(PhoneVerificationAttempt)
        .filter(
            PhoneVerificationAttempt.phone_number == phone_number,
            PhoneVerificationAttempt.kind == "start",
            PhoneVerificationAttempt.occurred_at >= window_start,
        )
        .count()
    )
    if per_number >= MAX_STARTS_PER_NUMBER_HOUR:
        raise RateLimited("too_many_starts_for_number", retry_after_seconds=3600)

    if user_id:
        per_user = (
            db.query(PhoneVerificationAttempt)
            .filter(
                PhoneVerificationAttempt.org_id == org_id,
                PhoneVerificationAttempt.user_id == user_id,
                PhoneVerificationAttempt.kind == "start",
                PhoneVerificationAttempt.occurred_at >= window_start,
            )
            .count()
        )
        if per_user >= MAX_STARTS_PER_USER_HOUR:
            raise RateLimited("too_many_starts_for_user", retry_after_seconds=3600)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


def start(
    db: Session,
    *,
    org_id: str,
    user_id: str | None,
    phone_number: str,
    display_name: str | None = None,
    channel: str = "sms",
    locale: str | None = None,
    audit_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Issue an OTP. Creates / updates the ``verified_phone_numbers`` row.

    Returns a dict the route can return verbatim.
    """
    if not phone_number or not phone_number.startswith("+"):
        raise ValueError("phone_number must be E.164")
    ctx = audit_ctx or {}

    # Rate limit BEFORE hitting the provider (no quota burn on spam).
    _check_rate_limits(db, org_id=org_id, user_id=user_id, phone_number=phone_number)

    # Resolve the channel up-front so misconfiguration fails fast
    # without burning a DB row.
    verify_channel = get_channel(channel)

    # Locate or create the row.
    row = (
        db.query(VerifiedPhoneNumber)
        .filter(
            VerifiedPhoneNumber.org_id == org_id,
            VerifiedPhoneNumber.phone_number == phone_number,
        )
        .first()
    )
    if row is None:
        row = VerifiedPhoneNumber(
            id=str(uuid.uuid4()),
            org_id=org_id,
            user_id=user_id,
            phone_number=phone_number,
            display_name=display_name,
            verified=False,
            verification_status="pending",
            country_code=country_from_e164(phone_number),
        )
        db.add(row)
        db.flush()

    if row.verification_status == "verified":
        raise VerificationAlreadyApproved(f"{phone_number} is already verified for this tenant")

    # Dispatch through the channel.
    try:
        with bind_communication_effect_session(db):
            result = verify_channel.start(
                recipient=phone_number,
                locale=locale,
                country_code=row.country_code,
            )
    except (ChannelError, ChannelConfigError) as exc:
        _record_attempt(
            db,
            org_id=org_id,
            user_id=user_id,
            phone_number=phone_number,
            kind="start",
            channel=channel,
            error_code=getattr(exc, "code", "unknown"),
            error_message=str(exc),
            ip_address=ctx.get("ip"),
            user_agent=ctx.get("ua"),
            request_id=ctx.get("request_id"),
        )
        raise

    # Persist the lifecycle pointers.
    row.verification_status = "pending"
    row.verification_channel = result.channel
    row.verification_request_sid = result.request_sid
    row.verification_started_at = _now()
    row.verification_attempts = 0
    row.last_verification_attempt_at = _now()
    if display_name and not row.display_name:
        row.display_name = display_name
    if user_id and not row.user_id:
        row.user_id = user_id
    db.commit()

    _record_attempt(
        db,
        org_id=org_id,
        user_id=user_id,
        phone_number=phone_number,
        kind="start",
        channel=result.channel,
        verification_request_sid=result.request_sid,
        ip_address=ctx.get("ip"),
        user_agent=ctx.get("ua"),
        request_id=ctx.get("request_id"),
    )

    return {
        "id": row.id,
        "phone_number": phone_number,
        "channel": result.channel,
        "status": row.verification_status,
        "expires_in_seconds": result.expires_in_seconds or DEFAULT_OTP_TTL_MINUTES * 60,
    }


def check(
    db: Session,
    *,
    org_id: str,
    user_id: str | None,
    phone_number: str,
    code: str,
    audit_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Submit ``code`` for ``phone_number``. Marks the row verified on approval."""
    ctx = audit_ctx or {}
    row = (
        db.query(VerifiedPhoneNumber)
        .filter(
            VerifiedPhoneNumber.org_id == org_id,
            VerifiedPhoneNumber.phone_number == phone_number,
        )
        .first()
    )
    if row is None:
        raise VerificationNotFound(f"No verification in flight for {phone_number}")
    if row.verification_status == "verified":
        raise VerificationAlreadyApproved(f"{phone_number} is already verified")

    # Local attempts cap — defence-in-depth even before the provider rejects.
    if row.verification_attempts >= MAX_CHECK_FAILURES:
        row.verification_status = "max_attempts"
        db.commit()
        _record_attempt(
            db,
            org_id=org_id,
            user_id=user_id,
            phone_number=phone_number,
            kind="check_failure",
            error_code="max_attempts_local",
            ip_address=ctx.get("ip"),
            user_agent=ctx.get("ua"),
            request_id=ctx.get("request_id"),
        )
        raise RateLimited("max_check_attempts", retry_after_seconds=3600)

    # Look up the channel the start() phase used, falling back to "sms"
    # for legacy rows that pre-date the channel column.
    channel_name = row.verification_channel or "sms"
    try:
        verify_channel = get_channel(channel_name)
    except ChannelConfigError:
        # The row was started on a channel we no longer have configured.
        # Treat as denied so the user can re-start on a working channel.
        row.verification_status = "denied"
        db.commit()
        raise

    try:
        with bind_communication_effect_session(db):
            result = verify_channel.check(
                recipient=phone_number,
                code=code,
                request_sid=row.verification_request_sid,
            )
    except ChannelError as exc:
        row.verification_attempts = (row.verification_attempts or 0) + 1
        row.last_verification_attempt_at = _now()
        db.commit()
        _record_attempt(
            db,
            org_id=org_id,
            user_id=user_id,
            phone_number=phone_number,
            kind="check_failure",
            channel=row.verification_channel,
            verification_request_sid=row.verification_request_sid,
            error_code=exc.code,
            error_message=exc.message,
            ip_address=ctx.get("ip"),
            user_agent=ctx.get("ua"),
            request_id=ctx.get("request_id"),
        )
        raise

    if result.valid:
        row.verification_status = "verified"
        row.verified = True
        row.verification_completed_at = _now()
        row.last_verification_attempt_at = _now()
        if user_id and not row.user_id:
            row.user_id = user_id
        db.commit()
        _record_attempt(
            db,
            org_id=org_id,
            user_id=user_id,
            phone_number=phone_number,
            kind="check_success",
            channel=row.verification_channel,
            verification_request_sid=row.verification_request_sid,
            ip_address=ctx.get("ip"),
            user_agent=ctx.get("ua"),
            request_id=ctx.get("request_id"),
        )
        return {
            "id": row.id,
            "phone_number": phone_number,
            "status": "verified",
            "verified_at": row.verification_completed_at.isoformat(),
        }

    # Provider returned status != approved (pending / canceled). Treat as failure.
    row.verification_attempts = (row.verification_attempts or 0) + 1
    row.last_verification_attempt_at = _now()
    db.commit()
    _record_attempt(
        db,
        org_id=org_id,
        user_id=user_id,
        phone_number=phone_number,
        kind="check_failure",
        channel=row.verification_channel,
        verification_request_sid=row.verification_request_sid,
        error_code=f"provider_status_{result.status}",
        ip_address=ctx.get("ip"),
        user_agent=ctx.get("ua"),
        request_id=ctx.get("request_id"),
    )
    raise ChannelError(
        "invalid_code",
        "The code is incorrect or expired.",
        http_status=400,
        provider=result.provider,
    )


def list_for(db: Session, *, org_id: str, user_id: str | None = None) -> list[dict[str, Any]]:
    """Return verified-number rows for the tenant (optionally a single user)."""
    q = db.query(VerifiedPhoneNumber).filter(VerifiedPhoneNumber.org_id == org_id)
    if user_id is not None:
        q = q.filter(VerifiedPhoneNumber.user_id == user_id)
    rows = q.order_by(VerifiedPhoneNumber.created_at.desc()).all()
    return [
        {
            "id": r.id,
            "phone_number": r.phone_number,
            "display_name": r.display_name,
            "verified": bool(r.verified),
            "verification_status": r.verification_status,
            "verification_channel": r.verification_channel,
            "country_code": r.country_code,
            "default_for_user": bool(r.default_for_user),
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "verification_completed_at": (
                r.verification_completed_at.isoformat() if r.verification_completed_at else None
            ),
        }
        for r in rows
    ]


def remove(
    db: Session,
    *,
    org_id: str,
    user_id: str | None,
    verification_id: str,
    audit_ctx: dict[str, Any] | None = None,
) -> None:
    """Remove a verified-number row (admin or user action).

    Forensic note: the ``phone_verification_attempts`` rows are kept —
    deletion is not retroactive. Only the routable row is removed.
    """
    row = (
        db.query(VerifiedPhoneNumber)
        .filter(
            VerifiedPhoneNumber.id == verification_id,
            VerifiedPhoneNumber.org_id == org_id,
        )
        .first()
    )
    if row is None:
        raise VerificationNotFound("not_found")
    if user_id is not None and row.user_id and row.user_id != user_id:
        # Per-user scoping: tenant_admins may delete any in their tenant,
        # but regular operators can only delete their own. The route
        # decides whether to pass user_id.
        raise VerificationNotFound("not_found")
    db.delete(row)
    db.commit()
