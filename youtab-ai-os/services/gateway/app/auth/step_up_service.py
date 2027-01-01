"""Phase B.3.a — step-up MFA service.

Two operations exposed:

* :func:`request_step_up` — accept an authenticated caller + scope,
  optionally require a fresh password re-entry (for the hardened
  scopes), rate-limit, and issue a 6-digit OTP to the caller's own
  email address via the existing SMTP relay.
* :func:`confirm_step_up` — validate the OTP, mint a short-lived
  (5-minute) HS256 JWT with ``type='step_up'`` and the requested
  scope. Downstream destructive endpoints consume this token via the
  :func:`app.auth.dependencies.require_step_up` dependency.

Rate limits (env-tunable):

* ``STEP_UP_MAX_PER_USER_HOUR`` — default 5, per (user_id, hour)
* ``STEP_UP_MAX_PER_IP_HOUR``   — default 10, per (ip_hash, hour)
* ``STEP_UP_OTP_TTL_MINUTES``   — default 5, OTP lifetime
* ``STEP_UP_TOKEN_TTL_MINUTES`` — default 5, minted step-up JWT lifetime
* ``STEP_UP_MAX_ATTEMPTS``      — default 3, per pending row

OWASP alignment (see also the migration docstring):

* A01 — every destructive endpoint enforces role AND scope. Missing
        either = 403.
* A02 — OTP stored SHA-256 hashed. Step-up JWT signed HS256 with the
        same secret rotation as the access token pool.
* A04 — two-phase (request + confirm), status field prevents replay
        after ``used``.
* A07 — attempts capped, per-user + per-IP rate limit windowed.
* A09 — auth_audit_log entries for every step of the flow.
"""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt
from app.auth import audit
from app.auth.passwords import verify_password
from app.auth.step_up_models import (
    SCOPES_REQUIRING_PASSWORD,
    STATUS_EXPIRED,
    STATUS_PENDING,
    STATUS_USED,
    VALID_SCOPES,
    StepUpPending,
)
from app.auth.step_up_templates import render_step_up_otp_email
from app.db.user_models import User
from app.email_verify import sender as email_sender
from app.security.effect_kill_switch import EffectKillSwitchRefused
from jwt import PyJWTError as JWTError
from sqlalchemy import and_
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _max_per_user_hour() -> int:
    # Default bumped from 5 -> 20 (Phase B.3.c.3-security-fix). Five
    # requests/hour is easily exhausted while debugging a single flow
    # (each new tab, each retry after a wrong OTP, each password
    # generator round costs one). 20 still caps run-away automation
    # attempts. Operators can tune via the STEP_UP_MAX_PER_USER_HOUR env.
    return int(os.getenv("STEP_UP_MAX_PER_USER_HOUR", "20"))


def _max_per_ip_hour() -> int:
    return int(os.getenv("STEP_UP_MAX_PER_IP_HOUR", "10"))


def _otp_ttl_minutes() -> int:
    return int(os.getenv("STEP_UP_OTP_TTL_MINUTES", "5"))


def _token_ttl_minutes() -> int:
    return int(os.getenv("STEP_UP_TOKEN_TTL_MINUTES", "5"))


def _max_attempts() -> int:
    return int(os.getenv("STEP_UP_MAX_ATTEMPTS", "3"))


def _jwt_secret() -> str:
    """Read the JWT signing secret from env.

    We reuse the same env var the access-token pool uses so a single
    rotation ripples through both. Missing = hard failure (not defaulting
    to a weak dev secret).
    """
    secret = os.getenv("JWT_SECRET")
    if not secret:
        raise RuntimeError("JWT_SECRET is not configured")
    return secret


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class StepUpError(RuntimeError):
    """Base for all step-up service errors."""

    def __init__(self, code: str, message: str, *, http_status: int = 400) -> None:
        self.code = code
        self.message = message
        self.http_status = http_status
        super().__init__(f"{code}: {message}")


class ScopeInvalidError(StepUpError):
    def __init__(self, scope: str) -> None:
        super().__init__(
            "scope_invalid",
            f"Unknown step-up scope {scope!r}.",
            http_status=400,
        )


class PasswordRequiredError(StepUpError):
    def __init__(self) -> None:
        super().__init__(
            "password_required",
            "This scope requires password re-entry along with the OTP.",
            http_status=400,
        )


class PasswordMismatchError(StepUpError):
    def __init__(self) -> None:
        super().__init__(
            "password_mismatch",
            "The password you entered is incorrect.",
            http_status=401,
        )


class StepUpRateLimitedError(StepUpError):
    def __init__(self, retry_after_seconds: int) -> None:
        self.retry_after = retry_after_seconds
        super().__init__(
            "rate_limited",
            f"Too many step-up requests. Try again in {retry_after_seconds}s.",
            http_status=429,
        )


class StepUpPendingNotFoundError(StepUpError):
    def __init__(self) -> None:
        super().__init__(
            "pending_not_found",
            "Step-up not found, expired, or already used.",
            http_status=404,
        )


class StepUpInvalidCodeError(StepUpError):
    def __init__(self, attempts_left: int) -> None:
        self.attempts_left = attempts_left
        super().__init__(
            "invalid_code",
            f"Incorrect code. {attempts_left} attempts remaining.",
            http_status=400,
        )


class StepUpMaxAttemptsError(StepUpError):
    def __init__(self) -> None:
        super().__init__(
            "max_attempts_reached",
            "Too many failed attempts. Please request a new code.",
            http_status=429,
        )


class StepUpTokenInvalidError(StepUpError):
    def __init__(self, reason: str = "Invalid step-up token.") -> None:
        super().__init__("step_up_invalid", reason, http_status=403)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hash_code(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _hash_pii(value: str | None) -> str | None:
    if not value:
        return None
    # Truncate to 64 chars so it fits the column and doesn't reveal length.
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:64]


def _random_otp() -> str:
    """Return a fresh 6-digit numeric OTP as a zero-padded string."""
    # secrets.randbelow is uniform; avoids modulo bias.
    return f"{secrets.randbelow(1_000_000):06d}"


def _new_id() -> str:
    return uuid.uuid4().hex


# ---------------------------------------------------------------------------
# Rate limiter (DB-based; Redis backend lands in PR 3d)
# ---------------------------------------------------------------------------


def _count_recent(
    db: Session,
    *,
    user_id: str | None = None,
    ip_hash: str | None = None,
    window: timedelta,
) -> int:
    """Count rows in step_up_pending created inside ``window`` for the
    given user or IP hash. One of the two filters must be set."""
    since = datetime.now(UTC) - window
    q = db.query(StepUpPending).filter(StepUpPending.created_at >= since)
    if user_id:
        q = q.filter(StepUpPending.user_id == user_id)
    if ip_hash:
        q = q.filter(StepUpPending.ip_hash == ip_hash)
    return q.count()


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RequestResult:
    pending_id: str
    expires_at: datetime
    ttl_seconds: int
    scope: str


def request_step_up(
    db: Session,
    *,
    caller: User,
    scope: str,
    password: str | None,
    ip: str | None = None,
    user_agent: str | None = None,
) -> RequestResult:
    """Issue a fresh step-up OTP to the caller's own email.

    Raises the concrete ``StepUpError`` subclasses so the route layer
    can map them 1:1 to HTTP status codes.
    """
    if scope not in VALID_SCOPES:
        raise ScopeInvalidError(scope)

    if scope in SCOPES_REQUIRING_PASSWORD:
        if not password:
            raise PasswordRequiredError()
        if not verify_password(password, caller.hashed_password):
            audit.record(
                db,
                kind="step_up_password_mismatch",
                org_id=caller.tenant_id,
                user_id=caller.id,
                payload={"scope": scope},
                ip_address=ip,
                user_agent=user_agent,
            )
            raise PasswordMismatchError()

    ip_hash = _hash_pii(ip)
    ua_hash = _hash_pii(user_agent)

    now = datetime.now(UTC)
    window = timedelta(hours=1)

    per_user = _count_recent(db, user_id=caller.id, window=window)
    if per_user >= _max_per_user_hour():
        raise StepUpRateLimitedError(int(window.total_seconds()))

    if ip_hash:
        per_ip = _count_recent(db, ip_hash=ip_hash, window=window)
        if per_ip >= _max_per_ip_hour():
            raise StepUpRateLimitedError(int(window.total_seconds()))

    # If an active pending row for the same (user, scope) exists, mark
    # it abandoned before creating the new one. This preserves the
    # partial UNIQUE invariant.
    db.query(StepUpPending).filter(
        and_(
            StepUpPending.user_id == caller.id,
            StepUpPending.scope == scope,
            StepUpPending.status == STATUS_PENDING,
        )
    ).update({StepUpPending.status: "abandoned"}, synchronize_session=False)

    code = _random_otp()
    row = StepUpPending(
        id=_new_id(),
        user_id=caller.id,
        scope=scope,
        code_hash=_hash_code(code),
        expires_at=now + timedelta(minutes=_otp_ttl_minutes()),
        attempts=0,
        status=STATUS_PENDING,
        ip_hash=ip_hash,
        user_agent_hash=ua_hash,
    )
    db.add(row)
    db.commit()

    # Deliver the plaintext OTP via the same SMTP relay used for verify.
    # HTML + text alternatives rendered from the branded template so
    # the recipient's client can pick whichever it prefers. The template
    # carries the security-warning banner + scope label so a non-technical
    # recipient can immediately tell whether the action matches something
    # they just did in the admin panel.
    rendered = render_step_up_otp_email(
        code=code,
        scope=scope,
        ttl_min=_otp_ttl_minutes(),
    )
    delivery_indeterminate = False
    try:
        email_sender.send(
            to_address=caller.email or caller.username,
            subject=rendered.subject,
            text_body=rendered.text,
            html_body=rendered.html,
            db=db,
        )
    except email_sender.SmtpRelayIndeterminateError:
        log.warning("step_up email outcome indeterminate; automatic resend refused")
        delivery_indeterminate = True
    except EffectKillSwitchRefused:
        # Emergency authority refusal is not an email-delivery incident and
        # must never be hidden behind a live-but-unusable pending challenge.
        raise
    except Exception:
        log.exception("step_up email send failed")
        # We keep the pending row alive so the user can resend without
        # crashing the whole flow. Downstream the confirm endpoint
        # will refuse if TTL passes.

    audit.record(
        db,
        kind="step_up_requested",
        org_id=caller.tenant_id,
        user_id=caller.id,
        payload={
            "scope": scope,
            "pending_id": row.id,
            "delivery_indeterminate": delivery_indeterminate,
        },
        ip_address=ip,
        user_agent=user_agent,
    )

    return RequestResult(
        pending_id=row.id,
        expires_at=row.expires_at,
        ttl_seconds=int((row.expires_at - now).total_seconds()),
        scope=scope,
    )


# ---------------------------------------------------------------------------
# Confirm
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConfirmResult:
    step_up_token: str
    scope: str
    expires_at: datetime


def confirm_step_up(
    db: Session,
    *,
    caller: User,
    pending_id: str,
    code: str,
    ip: str | None = None,
    user_agent: str | None = None,
) -> ConfirmResult:
    """Validate the OTP and mint the step-up JWT."""
    row = (
        db.query(StepUpPending)
        .filter(StepUpPending.id == pending_id)
        .with_for_update(of=StepUpPending)  # concurrent-safe
        .first()
    )
    if row is None:
        raise StepUpPendingNotFoundError()
    if row.user_id != caller.id:
        # Prevent one caller confirming another caller's pending id.
        raise StepUpPendingNotFoundError()
    if row.status != STATUS_PENDING:
        raise StepUpPendingNotFoundError()

    now = datetime.now(UTC)
    if row.expires_at <= now:
        row.status = STATUS_EXPIRED
        db.commit()
        raise StepUpPendingNotFoundError()

    if row.attempts >= _max_attempts():
        row.status = STATUS_EXPIRED
        db.commit()
        raise StepUpMaxAttemptsError()

    if _hash_code(code) != row.code_hash:
        row.attempts += 1
        attempts_left = _max_attempts() - row.attempts
        db.commit()
        audit.record(
            db,
            kind="step_up_invalid_code",
            org_id=caller.tenant_id,
            user_id=caller.id,
            payload={"scope": row.scope, "pending_id": row.id},
            ip_address=ip,
            user_agent=user_agent,
        )
        if attempts_left <= 0:
            raise StepUpMaxAttemptsError()
        raise StepUpInvalidCodeError(attempts_left)

    # Success — mark used, mint JWT.
    row.status = STATUS_USED
    row.used_at = now
    db.commit()

    exp = now + timedelta(minutes=_token_ttl_minutes())
    payload = {
        "sub": caller.id,
        "type": "step_up",
        "scope": row.scope,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": _new_id(),
    }
    token = jwt.encode(payload, _jwt_secret(), algorithm="HS256")

    audit.record(
        db,
        kind="step_up_confirmed",
        org_id=caller.tenant_id,
        user_id=caller.id,
        payload={"scope": row.scope, "pending_id": row.id},
        ip_address=ip,
        user_agent=user_agent,
    )

    return ConfirmResult(
        step_up_token=token,
        scope=row.scope,
        expires_at=exp,
    )


# ---------------------------------------------------------------------------
# Verifier (used by the FastAPI dep in app.auth.dependencies)
# ---------------------------------------------------------------------------


def verify_step_up_token(token: str, *, expected_scope: str, caller_id: str) -> dict:
    """Decode + validate a step-up JWT.

    Raises :class:`StepUpTokenInvalidError` on any failure. Returns the
    decoded payload on success (currently unused by callers but handy
    for logging).
    """
    if not token:
        raise StepUpTokenInvalidError("Missing step-up token.")

    try:
        payload = jwt.decode(token, _jwt_secret(), algorithms=["HS256"])
    except JWTError as exc:
        raise StepUpTokenInvalidError(f"Invalid step-up token: {exc}") from exc

    if payload.get("type") != "step_up":
        raise StepUpTokenInvalidError("Token is not a step-up token.")
    if payload.get("scope") != expected_scope:
        raise StepUpTokenInvalidError("Step-up scope mismatch.")
    if payload.get("sub") != caller_id:
        raise StepUpTokenInvalidError("Step-up token owner mismatch.")

    exp = payload.get("exp")
    if not exp or datetime.now(UTC).timestamp() >= exp:
        raise StepUpTokenInvalidError("Step-up token expired.")

    return payload


__all__ = [
    "ConfirmResult",
    "PasswordMismatchError",
    "PasswordRequiredError",
    "RequestResult",
    "ScopeInvalidError",
    "StepUpError",
    "StepUpInvalidCodeError",
    "StepUpMaxAttemptsError",
    "StepUpPendingNotFoundError",
    "StepUpRateLimitedError",
    "StepUpTokenInvalidError",
    "confirm_step_up",
    "request_step_up",
    "verify_step_up_token",
]
