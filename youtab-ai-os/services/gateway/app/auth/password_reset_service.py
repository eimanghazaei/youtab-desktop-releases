"""Phase 5.D — email-driven password reset.

Two operations:

* :func:`request_reset` — issues a 6-digit OTP to the user's verified
  email via the 5.B :class:`EmailSmtpChannel`. Writes a row to
  ``password_reset_tokens`` (already shipped by Phase 5.0).
* :func:`confirm_reset` — validates the code, applies the new password
  via the existing Phase 5.0 password policy + bcrypt, revokes all
  refresh tokens.

Both operations write to ``auth_audit_log``. Rate limit: max 3 reset
requests per email per hour (mirrors the 5.B verification limit) —
enforced through the same ``email_messages`` substrate so the limit
is shared with normal email-verification spam.

OWASP A07 anchor: this is the first email-driven password recovery
flow on the platform; everything before relied on operator
intervention (manual ADMIN_PASSWORD rotation).
"""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from app.auth.audit import record as audit_record
from app.auth.passwords import hash_password, validate_policy
from app.db.user_models import PasswordResetToken, User, UserSession
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


RESET_TTL_MINUTES = int(os.getenv("PASSWORD_RESET_TTL_MINUTES", "15"))
RESET_MAX_PER_EMAIL_HOUR = int(os.getenv("PASSWORD_RESET_MAX_PER_HOUR", "3"))


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ResetRateLimited(RuntimeError):
    def __init__(self, retry_after_seconds: int):
        self.retry_after = retry_after_seconds
        super().__init__("reset_rate_limited")


class ResetInvalid(RuntimeError):
    def __init__(self, code: str = "invalid_reset_token"):
        self.code = code
        super().__init__(code)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class StepUpRequired(RuntimeError):
    """Phase 5.F.1 item 4 — raised when a strict-tenant user attempts
    to confirm a password reset without a valid step-up MFA grant
    (scope=password_reset). The 5.D email-only reset path is open to
    non-strict tenants; strict tenants must complete TOTP step-up
    BEFORE the reset confirmation goes through.

    Route layer maps to HTTP 403 with ``code='step_up_required'``.
    Audit row with ``kind='safety_strict_enforcement_block'``.
    """


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _hash_code(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _gen_code() -> str:
    return "".join(secrets.choice("0123456789") for _ in range(6))


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


def request_reset(
    db: Session,
    *,
    email: str,
    org_id: str | None = None,
    locale: str = "en",
    ip: str | None = None,
    ua: str | None = None,
) -> dict:
    """Issue a reset OTP to ``email`` if it matches a User row.

    SECURITY: the response is the SAME regardless of whether the
    address exists in our DB. We never leak which addresses are
    registered to attackers probing the endpoint. The audit log
    records the truth.
    """
    norm = (email or "").strip().lower()

    # Rate limit by address — sliding hour window using prior
    # password_reset_tokens rows.
    window_start = _now() - timedelta(hours=1)
    matching_user = (
        db.query(User).filter(User.email == norm).order_by(User.created_at.desc()).first()
    )

    # Always-200 response. Internal flow:
    if matching_user is None:
        audit_record(
            db,
            org_id=(org_id or "unknown"),
            user_id=None,
            kind="password_reset_requested_unknown_address",
            payload={"email": norm},
            ip_address=ip,
            user_agent=ua,
        )
        return {"ok": True, "delivered": "if_account_exists"}

    recent = (
        db.query(PasswordResetToken)
        .filter(
            PasswordResetToken.user_id == matching_user.id,
            PasswordResetToken.issued_at >= window_start,
        )
        .count()
    )
    if recent >= RESET_MAX_PER_EMAIL_HOUR:
        audit_record(
            db,
            org_id=matching_user.org_id,
            user_id=matching_user.id,
            kind="password_reset_rate_limited",
            ip_address=ip,
            user_agent=ua,
        )
        raise ResetRateLimited(retry_after_seconds=3600)

    code = _gen_code()
    token_row = PasswordResetToken(
        id=str(uuid.uuid4()),
        user_id=matching_user.id,
        org_id=matching_user.org_id,
        token_hash=_hash_code(code),
        expires_at=_now() + timedelta(minutes=RESET_TTL_MINUTES),
        requested_ip=(ip or "")[:255] or None,
        requested_user_agent=(ua or "")[:512] or None,
    )
    db.add(token_row)
    db.commit()

    # Hand off to the 5.B email channel — lazy import keeps service
    # importable in test environments without the channel registry.
    from app.email_verify import sender, templates

    rendered = templates.render_otp(
        code=code,
        locale=locale,
        ttl_minutes=RESET_TTL_MINUTES,
        brand="Youtab",
    )
    # Customize subject for reset semantics.
    subject = rendered.subject.replace("verification code", "password reset code")

    try:
        send_result = sender.send(
            to_address=norm,
            subject=subject,
            text_body=rendered.text.replace("verification code", "password reset code"),
            html_body=rendered.html.replace("verification code", "password reset code"),
            headers={"X-Youtab-Reset-Token-Id": token_row.id},
            db=db,
        )
    except sender.SmtpRelayIndeterminateError as exc:
        log.warning(
            "password_reset email outcome indeterminate for user=%s err=%s",
            matching_user.id,
            exc,
        )
        audit_record(
            db,
            org_id=matching_user.org_id,
            user_id=matching_user.id,
            kind="password_reset_email_indeterminate",
            payload={"error": str(exc), "automatic_resend": False},
            ip_address=ip,
            user_agent=ua,
        )
        return {"ok": True, "delivered": "if_account_exists"}
    except sender.SmtpRelayError as exc:
        log.warning(
            "password_reset email send failed for user=%s err=%s",
            matching_user.id,
            exc,
        )
        # Still return success to avoid leaking address validity.
        audit_record(
            db,
            org_id=matching_user.org_id,
            user_id=matching_user.id,
            kind="password_reset_email_send_failed",
            payload={"error": str(exc)},
            ip_address=ip,
            user_agent=ua,
        )
        return {"ok": True, "delivered": "if_account_exists"}

    audit_record(
        db,
        org_id=matching_user.org_id,
        user_id=matching_user.id,
        kind="password_reset_requested",
        payload={"provider": send_result.provider},
        ip_address=ip,
        user_agent=ua,
    )
    return {"ok": True, "delivered": "if_account_exists"}


def confirm_reset(
    db: Session,
    *,
    email: str,
    code: str,
    new_password: str,
    ip: str | None = None,
    ua: str | None = None,
) -> dict:
    """Validate code + new password, apply rotation, revoke all sessions."""
    norm = (email or "").strip().lower()
    user = db.query(User).filter(User.email == norm).first()
    if user is None:
        raise ResetInvalid("invalid_reset_token")

    # Phase 5.F.1 item 4 — strict-mode gate. A strict-tenant user must
    # have completed a recent TOTP step-up (scope=password_reset) BEFORE
    # confirming a password reset. Without that grant, the email-only
    # path is closed — defends against email-takeover full-account-takeover.
    from app.admin.safety_controls.audit_kinds import (
        SAFETY_STRICT_ENFORCEMENT_BLOCK,
    )
    from app.admin.safety_controls.strict import is_org_strict

    if is_org_strict(db, user.org_id):
        from app.auth.mfa_service import has_valid_step_up

        if not has_valid_step_up(db, user_id=user.id, scope="password_reset"):
            audit_record(
                db,
                org_id=user.org_id,
                user_id=user.id,
                kind=SAFETY_STRICT_ENFORCEMENT_BLOCK,
                payload={
                    "site": "auth.password_reset.confirm_reset",
                    "attempted_value": {"action": "confirm_reset_without_step_up"},
                    "required_scope": "password_reset",
                },
                ip_address=ip,
                user_agent=ua,
            )
            raise StepUpRequired("step_up_required_for_password_reset")

    # Look up active, non-expired, non-consumed token whose hash matches.
    submitted_hash = _hash_code((code or "").strip())
    token = (
        db.query(PasswordResetToken)
        .filter(
            PasswordResetToken.user_id == user.id,
            PasswordResetToken.token_hash == submitted_hash,
            PasswordResetToken.consumed_at.is_(None),
            PasswordResetToken.expires_at > _now(),
        )
        .first()
    )
    if token is None:
        # OWASP A07 — brute-force defence. The code is a 6-digit OTP; without
        # a per-account cap an attacker who has triggered a reset could grind
        # the 10^6 space within the 15-minute TTL. On any wrong code we
        # consume ALL of this user's active reset tokens, so each issued code
        # is worth exactly one guess. Combined with the 3-per-hour request
        # cap this bounds the attacker to a handful of guesses per hour. A
        # legitimate user who mistypes simply requests a fresh code.
        active = (
            db.query(PasswordResetToken)
            .filter(
                PasswordResetToken.user_id == user.id,
                PasswordResetToken.consumed_at.is_(None),
                PasswordResetToken.expires_at > _now(),
            )
            .all()
        )
        for t in active:
            t.consumed_at = _now()
        db.commit()
        audit_record(
            db,
            org_id=user.org_id,
            user_id=user.id,
            kind="password_reset_confirm_failed",
            payload={"invalidated_tokens": len(active)},
            ip_address=ip,
            user_agent=ua,
        )
        raise ResetInvalid("invalid_reset_token")

    # Enforce password policy (Phase 5.0).
    violations = validate_policy(new_password)
    if violations:
        raise ValueError(f"password_policy_violation: {[v.code for v in violations]}")

    user.hashed_password = hash_password(new_password)
    user.password_changed_at = _now()
    user.must_change_password = False
    user.failed_login_count = 0
    user.locked = False
    user.locked_at = None
    user.locked_reason = None

    token.consumed_at = _now()

    # Revoke ALL refresh tokens — recovery rotation invalidates every
    # existing session, forcing re-login under the new password.
    db.query(UserSession).filter(
        UserSession.user_id == user.id,
        UserSession.revoked.is_(False),
    ).update(
        {
            UserSession.revoked: True,
            UserSession.revoked_at: _now(),
            UserSession.revoked_reason: "password_reset",
        },
        synchronize_session=False,
    )

    db.commit()

    audit_record(
        db,
        org_id=user.org_id,
        user_id=user.id,
        kind="password_reset_completed",
        ip_address=ip,
        user_agent=ua,
    )
    return {"ok": True, "user_id": user.id}


__all__ = [
    "request_reset",
    "confirm_reset",
    "ResetRateLimited",
    "ResetInvalid",
    "StepUpRequired",
    "RESET_TTL_MINUTES",
    "RESET_MAX_PER_EMAIL_HOUR",
]
