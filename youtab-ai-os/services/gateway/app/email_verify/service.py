"""Email verification service (Phase 5.B).

Mirrors the structure of :mod:`app.voice.verify_service` but keyed on
email addresses instead of E.164 numbers. Owns:

* Rate limiting (per-address, per-user, per-hour).
* DB lifecycle of ``email_verifications`` rows.
* OTP code generation + SHA-256 hashing (plaintext NEVER stored).
* Suppression-list enforcement (hard bounces refuse re-send).
* Append-only ``email_messages`` log for every relay handoff.

Rate limits (env-tunable):

* ``EMAIL_VERIFY_MAX_STARTS_PER_ADDRESS_HOUR`` — default 3
* ``EMAIL_VERIFY_MAX_STARTS_PER_USER_HOUR``    — default 10
* ``EMAIL_VERIFY_MAX_CHECK_FAILURES``          — default 5
* ``EMAIL_VERIFY_OTP_TTL_MINUTES``             — default 10

OWASP mapping:

* A02 — code stored only as SHA-256 hash.
* A04 — start enforces rate limit BEFORE handing off to the SMTP relay,
        so a spammer can't burn our quota.
* A07 — local attempt cap + provider-side rejection.
* A09 — ``email_messages`` is append-only; bounces feed audit.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from app.db.email_verify_models import (
    EmailBounce,
    EmailMessage,
    EmailVerification,
)
from app.email_verify import sender, templates
from app.email_verify.sender import SmtpRelayError, SmtpRelayIndeterminateError
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


# RFC 5322 is huge; this regex is the pragmatic 99% match also used by
# many production systems. The SMTP relay does the final word.
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


MAX_STARTS_PER_ADDRESS_HOUR = int(os.getenv("EMAIL_VERIFY_MAX_STARTS_PER_ADDRESS_HOUR", "3"))
MAX_STARTS_PER_USER_HOUR = int(os.getenv("EMAIL_VERIFY_MAX_STARTS_PER_USER_HOUR", "10"))
MAX_CHECK_FAILURES = int(os.getenv("EMAIL_VERIFY_MAX_CHECK_FAILURES", "5"))
OTP_TTL_MINUTES = int(os.getenv("EMAIL_VERIFY_OTP_TTL_MINUTES", "10"))


# ---------------------------------------------------------------------------
# Exceptions — same shape as voice.verify_service for route-layer symmetry
# ---------------------------------------------------------------------------


class RateLimited(RuntimeError):
    def __init__(self, code: str, retry_after_seconds: int):
        self.code = code
        self.retry_after = retry_after_seconds
        super().__init__(code)


class VerificationNotFound(ValueError):
    pass


class VerificationAlreadyApproved(ValueError):
    pass


class InvalidEmail(ValueError):
    pass


class AddressSuppressed(RuntimeError):
    """The address is on the suppression list (prior hard bounce / complaint)."""


class EmailVerifyError(RuntimeError):
    """A non-retriable failure surface for the route layer."""

    def __init__(self, code: str, message: str, *, http_status: int | None = None):
        self.code = code
        self.message = message
        self.http_status = http_status
        super().__init__(f"{code}: {message}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _normalise_email(email: str) -> str:
    """Lower-case + trim. We do NOT do address-parsing tricks beyond that —
    the local-part casing is *technically* significant by RFC, but every
    real-world MTA folds it. Tenant-isolation relies on this folding so
    Alice@A.com and alice@a.com don't end up as two rows in one tenant.
    """
    e = (email or "").strip().lower()
    if not _EMAIL_RE.match(e):
        raise InvalidEmail(f"Not a valid email: {email!r}")
    return e


def _hash_code(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _gen_otp() -> str:
    """6-digit OTP, generated with secrets.choice for crypto entropy."""
    return "".join(secrets.choice("0123456789") for _ in range(6))


def _check_suppressed(db: Session, *, email: str) -> None:
    """Refuse to send if the address has any hard bounce on record.

    The suppression check is global across tenants — if Gmail says an
    address doesn't exist, that's true for everyone.
    """
    hit = (
        db.query(EmailBounce.id)
        .filter(
            EmailBounce.email == email,
            EmailBounce.hard.is_(True),
        )
        .first()
    )
    if hit is not None:
        raise AddressSuppressed(f"{email} is on the hard-bounce suppression list")


def _check_rate_limits(db: Session, *, org_id: str, user_id: str | None, email: str) -> None:
    window = _now() - timedelta(hours=1)
    per_addr = (
        db.query(EmailMessage)
        .filter(
            EmailMessage.to_address == email,
            EmailMessage.kind == "verification",
            EmailMessage.queued_at >= window,
        )
        .count()
    )
    if per_addr >= MAX_STARTS_PER_ADDRESS_HOUR:
        raise RateLimited("too_many_starts_for_address", retry_after_seconds=3600)

    if user_id:
        per_user = (
            db.query(EmailMessage)
            .join(
                EmailVerification,
                EmailVerification.id == EmailMessage.verification_id,
            )
            .filter(
                EmailMessage.org_id == org_id,
                EmailVerification.user_id == user_id,
                EmailMessage.kind == "verification",
                EmailMessage.queued_at >= window,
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
    email: str,
    display_name: str | None = None,
    locale: str | None = None,
) -> dict[str, Any]:
    """Issue an OTP email. Creates or refreshes the ``email_verifications`` row.

    Returns a dict the route can return verbatim.
    """
    norm = _normalise_email(email)

    _check_rate_limits(db, org_id=org_id, user_id=user_id, email=norm)
    _check_suppressed(db, email=norm)

    # Locate / create the row.
    row = (
        db.query(EmailVerification)
        .filter(
            EmailVerification.org_id == org_id,
            EmailVerification.email == norm,
        )
        .first()
    )
    if row is None:
        row = EmailVerification(
            id=str(uuid.uuid4()),
            org_id=org_id,
            user_id=user_id,
            email=norm,
            display_name=display_name,
            verified=False,
            verification_status="pending",
            locale=(locale or templates.DEFAULT_LOCALE)[:8],
        )
        db.add(row)
        db.flush()

    if row.verification_status == "verified":
        raise VerificationAlreadyApproved(f"{norm} is already verified")

    # Generate + hash a fresh OTP each start. Old codes invalidated.
    code = _gen_otp()
    row.code_hash = _hash_code(code)
    row.verification_status = "pending"
    row.verification_mode = "otp"
    row.started_at = _now()
    row.expires_at = _now() + timedelta(minutes=OTP_TTL_MINUTES)
    row.attempts = 0
    row.last_attempt_at = _now()
    if display_name and not row.display_name:
        row.display_name = display_name
    if user_id and not row.user_id:
        row.user_id = user_id
    if locale:
        row.locale = locale[:8]

    rendered = templates.render_otp(
        code=code,
        locale=row.locale,
        ttl_minutes=OTP_TTL_MINUTES,
    )

    # Try to send. If the relay refuses we still keep the row (so the
    # operator can see the failure in the audit log), but raise so the
    # API layer surfaces a 502/503.
    msg_row = EmailMessage(
        org_id=org_id,
        verification_id=row.id,
        message_id="<pending>",
        kind="verification",
        from_address=(os.getenv("MAIL_SENDER") or f"direct@{os.getenv('MAIL_DOMAIN','youtab.io')}"),
        to_address=norm,
        subject=rendered.subject[:512],
        locale=row.locale,
        template="otp_v1",
        provider="smtp_relay",
        status="queued",
    )
    db.add(msg_row)
    db.flush()

    try:
        result = sender.send(
            to_address=norm,
            subject=rendered.subject,
            text_body=rendered.text,
            html_body=rendered.html,
            headers={"X-Youtab-Verification-Id": row.id},
            db=db,
        )
    except SmtpRelayIndeterminateError as exc:
        msg_row.status = "indeterminate"
        msg_row.error_code = exc.code
        msg_row.error_message = exc.message
        row.provider = "smtp_relay"
        db.commit()
        raise EmailVerifyError(
            "relay_delivery_indeterminate",
            "SMTP DATA outcome is unknown; automatic resend is refused",
            http_status=503,
        ) from exc
    except SmtpRelayError as exc:
        msg_row.status = "failed"
        msg_row.error_code = exc.code
        msg_row.error_message = exc.message
        row.provider = "smtp_relay"
        db.commit()
        raise EmailVerifyError("relay_unavailable", exc.message, http_status=503) from exc

    msg_row.status = "faked" if result.provider == "smtp_relay_fake" else "sent"
    msg_row.provider = result.provider
    msg_row.message_id = result.message_id or msg_row.message_id
    msg_row.sent_at = _now()
    row.provider = result.provider
    db.commit()

    return {
        "id": row.id,
        "email": norm,
        "channel": "email",
        "status": row.verification_status,
        "mode": row.verification_mode,
        "provider": result.provider,
        "expires_in_seconds": OTP_TTL_MINUTES * 60,
    }


def check(
    db: Session,
    *,
    org_id: str,
    user_id: str | None,
    email: str,
    code: str,
) -> dict[str, Any]:
    """Validate ``code`` for ``email``. Marks the row verified on match."""
    norm = _normalise_email(email)
    row = (
        db.query(EmailVerification)
        .filter(
            EmailVerification.org_id == org_id,
            EmailVerification.email == norm,
        )
        .first()
    )
    if row is None:
        raise VerificationNotFound(f"No verification in flight for {norm}")
    if row.verification_status == "verified":
        raise VerificationAlreadyApproved(f"{norm} is already verified")

    if row.attempts >= MAX_CHECK_FAILURES:
        row.verification_status = "max_attempts"
        db.commit()
        raise RateLimited("max_check_attempts", retry_after_seconds=3600)

    if row.expires_at and _now() > row.expires_at:
        row.verification_status = "expired"
        db.commit()
        raise EmailVerifyError(
            "expired",
            "The verification code has expired. Request a new one.",
            http_status=400,
        )

    submitted = (code or "").strip()
    if not submitted or row.code_hash is None or _hash_code(submitted) != row.code_hash:
        row.attempts = (row.attempts or 0) + 1
        row.last_attempt_at = _now()
        db.commit()
        raise EmailVerifyError(
            "invalid_code",
            "The code is incorrect or expired.",
            http_status=400,
        )

    row.verification_status = "verified"
    row.verified = True
    row.completed_at = _now()
    row.last_attempt_at = _now()
    row.code_hash = None  # one-shot — invalidate after success
    if user_id and not row.user_id:
        row.user_id = user_id
    db.commit()

    return {
        "id": row.id,
        "email": norm,
        "status": "verified",
        "verified_at": row.completed_at.isoformat(),
    }


def list_for(db: Session, *, org_id: str, user_id: str | None = None) -> list[dict[str, Any]]:
    q = db.query(EmailVerification).filter(EmailVerification.org_id == org_id)
    if user_id is not None:
        q = q.filter(EmailVerification.user_id == user_id)
    rows = q.order_by(EmailVerification.created_at.desc()).all()
    return [
        {
            "id": r.id,
            "email": r.email,
            "display_name": r.display_name,
            "verified": bool(r.verified),
            "verification_status": r.verification_status,
            "verification_mode": r.verification_mode,
            "locale": r.locale,
            "provider": r.provider,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "completed_at": r.completed_at.isoformat() if r.completed_at else None,
        }
        for r in rows
    ]


def remove(
    db: Session,
    *,
    org_id: str,
    user_id: str | None,
    verification_id: str,
) -> None:
    row = (
        db.query(EmailVerification)
        .filter(
            EmailVerification.id == verification_id,
            EmailVerification.org_id == org_id,
        )
        .first()
    )
    if row is None:
        raise VerificationNotFound("not_found")
    if user_id is not None and row.user_id and row.user_id != user_id:
        raise VerificationNotFound("not_found")
    db.delete(row)
    db.commit()


__all__ = [
    "start",
    "check",
    "list_for",
    "remove",
    "RateLimited",
    "VerificationNotFound",
    "VerificationAlreadyApproved",
    "InvalidEmail",
    "AddressSuppressed",
    "EmailVerifyError",
    "MAX_STARTS_PER_ADDRESS_HOUR",
    "MAX_STARTS_PER_USER_HOUR",
    "MAX_CHECK_FAILURES",
    "OTP_TTL_MINUTES",
]
