"""Phase B.2 — public register + verify service.

Two-phase-commit signup flow (ADR-0016 email + OAuth-only auth):

    POST /v1/auth/register
      -> start_registration()
      -> INSERT pending_registrations (bcrypt password_hash, sha256
         code_hash, expires_at NOW+5min, status='pending')
      -> Send OTP welcome email via existing SMTP relay
      -> Return { pending_id }

    POST /v1/auth/verify
      -> verify_registration()
      -> SELECT pending_registrations WHERE id + status=pending
      -> Check code_hash == sha256(code), attempts < 5, not expired
      -> Transaction:
           a. INSERT users (email, hashed_password, first_name,
              last_name, birth_date, full_name = "First Last",
              email_verified=true, active=true)
           b. UPDATE pending_registrations SET status='verified',
              verified_at=NOW
           c. INSERT auth_audit_log (kind='user_registered')
      -> Issue access JWT + refresh session (multi-device)
      -> Return { access_token, refresh_token, user }

Password rules (public signup, overrides existing strict policy):
* Min 8 characters
* At least 1 letter [A-Za-z]
* At least 1 digit [0-9]
* Allowed symbols whitelist: ! @ # $ % & * _ - + = . ?
* Any character outside whitelist → 400 password_illegal_characters

Rate limits (env-tunable):
* SIGNUP_MAX_REGISTER_PER_IP_HOUR   — default 3
* SIGNUP_MAX_VERIFY_ATTEMPTS        — default 5 (per pending_id)
* SIGNUP_OTP_TTL_MINUTES            — default 5

OWASP mapping:
* A02 — bcrypt(password, cost=12) via app.auth.passwords.hash_password.
        Code stored only as SHA-256 hash; plaintext code never
        persisted (only sent in email).
* A04 — Two-phase commit prevents DB pollution + email lockout.
        Partial UNIQUE(email) WHERE status='pending' enforces
        one-active-pending-per-email at DB layer (defence in depth).
* A07 — 5-attempt cap on code checks + rate limit on start.
* A09 — auth_audit_log entries for registration_started + user_registered.

Multi-device support: on verify, we issue one refresh_token via
app.auth.sessions.issue(). The user may repeat login (B.3) from
different devices; each device gets its own refresh session row.
One users row, many user_sessions rows.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import uuid
from datetime import UTC, date, datetime, timedelta
from typing import Any

from app.auth import audit, sessions
from app.auth.passwords import hash_password
from app.auth.pending_registration_models import (
    STATUS_EXPIRED,
    STATUS_PENDING,
    STATUS_VERIFIED,
    PendingRegistration,
)
from app.auth.register_templates import render_signup_email
from app.auth.tokens import create_access_token
from app.db.user_models import (
    PLATFORM_TENANT_ID,
    ROLE_VIEWER,
    User,
)
from app.email_verify import sender
from sqlalchemy.orm import Session

# ---------------------------------------------------------------------------
# Configuration (env-tunable, read at call time so tests can patch)
# ---------------------------------------------------------------------------


#: Prefix for the scope of one signup that has not become an account yet.
#:
#: A pending registration is not a tenant's row — there is no tenant, because
#: there is no account. It is, however, the most personal row the product ever
#: writes: an email, a password hash, a legal name and a date of birth, held
#: for whoever finishes the signup. It used to be written into `_public`, the
#: tenant shared by every self-registered customer, which is the one place it
#: must never be.
#:
#: Each attempt gets its own scope, derived from its own id, exactly as
#: `personal_tenant_id` derives an account's from its user id.
SIGNUP_TENANT_PREFIX = "org_signup_"


def signup_tenant_id(pending_id: str) -> str:
    """The scope of one signup attempt, belonging to nobody else.

    Derived and not random, for the same reason `personal_tenant_id` is: a
    scope you can recompute is one a migration can verify afterwards.
    """
    pending_id = (pending_id or "").strip()
    if not pending_id:
        raise ValueError("a signup scope needs the signup it belongs to")
    return f"{SIGNUP_TENANT_PREFIX}{pending_id}"


#: Prefix for a tenant that belongs to exactly one person. `org_` matches the
#: convention already in the codebase (`org_youtab`), and the prefix exists so
#: a tenant id is never mistaken for a bare user id in a log line or a query.
PERSONAL_TENANT_PREFIX = "org_"


def personal_tenant_id(user_id: str) -> str:
    """The tenant belonging to one account, and to nobody else.

    Every self-signup used to land in one shared tenant, `_public`. The
    docstring above still describes that as a holding pen with the transition
    to per-account orgs left for "a later phase"; this is that phase.

    Shared was never only a tidiness problem. Tenant is the scope almost
    everything else is keyed on — memory, files, calls, phone numbers — so one
    shared tenant means every isolation check written as "same org" separates
    nobody. The wallet had exactly that bug and it was found because two
    customers were sharing a balance; the same shape was waiting in every
    other table keyed on `org_id` alone.

    Derived from the user id rather than random, and that is load-bearing: it
    makes the mapping reproducible, so the migration that moves existing
    accounts out of `_public` can be re-run, checked, and reasoned about
    afterwards instead of being a one-way scramble nobody can verify.
    """
    user_id = (user_id or "").strip()
    if not user_id:
        # The same rule the wallet learned: a scope with no owner is worse
        # than no scope, because it looks like one.
        raise ValueError("a personal tenant needs an account to belong to")
    return f"{PERSONAL_TENANT_PREFIX}{user_id}"


def _max_register_per_ip_hour() -> int:
    return int(os.getenv("SIGNUP_MAX_REGISTER_PER_IP_HOUR", "3"))


def _max_verify_attempts() -> int:
    return int(os.getenv("SIGNUP_MAX_VERIFY_ATTEMPTS", "5"))


def _otp_ttl_minutes() -> int:
    return int(os.getenv("SIGNUP_OTP_TTL_MINUTES", "5"))


# Password whitelist per owner spec (Eiman 2026-07-05):
#   letters (a-z, A-Z), digits (0-9), and the specific symbol set.
_PW_SYMBOL_WHITELIST = "!@#$%&*_-+=.?"
_PW_ALLOWED_CHARS = re.compile(r"^[A-Za-z0-9" + re.escape(_PW_SYMBOL_WHITELIST) + r"]+$")
_PW_HAS_LETTER = re.compile(r"[A-Za-z]")
_PW_HAS_DIGIT = re.compile(r"\d")

SIGNUP_PASSWORD_MIN_LENGTH = 8
SIGNUP_PASSWORD_MAX_LENGTH = 72  # bcrypt truncates at 72 bytes


# ---------------------------------------------------------------------------
# Exceptions (mirror app.email_verify.service shape for route symmetry)
# ---------------------------------------------------------------------------


class RegisterError(RuntimeError):
    """Base for all register/verify service errors."""

    def __init__(self, code: str, message: str, *, http_status: int = 400) -> None:
        self.code = code
        self.message = message
        self.http_status = http_status
        super().__init__(f"{code}: {message}")


class RegisterRateLimitedError(RegisterError):
    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__(
            code="rate_limited",
            message=f"Too many signups from this address. Try again in {retry_after_seconds} seconds.",
            http_status=429,
        )
        self.retry_after = retry_after_seconds


class InvalidEmailError(RegisterError):
    def __init__(self, msg: str = "Invalid email address.") -> None:
        super().__init__("invalid_email", msg, http_status=400)


class InvalidBirthDateError(RegisterError):
    def __init__(
        self,
        msg: str = "Birth date must be YYYY-MM-DD (ISO 8601) or DD/MM/YYYY.",
    ) -> None:
        super().__init__("invalid_birth_date", msg, http_status=400)


class PasswordMismatchError(RegisterError):
    def __init__(self) -> None:
        super().__init__(
            "password_mismatch",
            "Password and confirmation do not match.",
            http_status=400,
        )


class WeakPasswordError(RegisterError):
    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        super().__init__(
            "password_too_weak",
            "; ".join(violations),
            http_status=400,
        )


class InvalidNameError(RegisterError):
    def __init__(self, field: str) -> None:
        super().__init__(
            f"{field}_required",
            f"{field.replace('_', ' ').title()} is required.",
            http_status=400,
        )


class AlreadyRegisteredError(RegisterError):
    def __init__(self) -> None:
        super().__init__(
            "already_registered",
            "An account with this email already exists.",
            http_status=409,
        )


class PendingSignupExistsError(RegisterError):
    def __init__(self) -> None:
        super().__init__(
            "pending_signup_exists",
            "A signup for this email is already in progress. Check your inbox for the code.",
            http_status=409,
        )


class PendingNotFoundError(RegisterError):
    def __init__(self) -> None:
        super().__init__(
            "pending_not_found",
            "Pending registration not found, expired, or already used.",
            http_status=404,
        )


class InvalidCodeError(RegisterError):
    def __init__(self, attempts_left: int) -> None:
        super().__init__(
            "invalid_code",
            f"Incorrect code. {attempts_left} attempts remaining.",
            http_status=400,
        )
        self.attempts_left = attempts_left


class MaxAttemptsReachedError(RegisterError):
    def __init__(self) -> None:
        super().__init__(
            "max_attempts_reached",
            "Too many failed attempts. Please start over.",
            http_status=429,
        )


class EmailSendFailedError(RegisterError):
    def __init__(self, upstream: str) -> None:
        super().__init__(
            "email_send_failed",
            f"Could not deliver verification email: {upstream}",
            http_status=502,
        )


class EmailDeliveryIndeterminateError(RegisterError):
    def __init__(self) -> None:
        super().__init__(
            "email_delivery_indeterminate",
            "SMTP may have accepted the verification email; automatic resend is refused.",
            http_status=503,
        )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


# Pragmatic RFC-5322 subset — mirror app.email_verify.service pattern.
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def _normalize_email(email: str) -> str:
    """Lower-case + strip. Callers store the normalized form."""
    e = (email or "").strip().lower()
    if not e or not _EMAIL_RE.match(e):
        raise InvalidEmailError()
    if len(e) > 320:
        raise InvalidEmailError("Email is too long.")
    return e


def _parse_birth_date(raw: str) -> date:
    """Parse a birth date. Accept ISO 8601 (YYYY-MM-DD) or DD/MM/YYYY.

    HTML ``<input type="date">`` submits ISO 8601 by default; older UI +
    third-party clients may still send DD/MM/YYYY. Backwards-compat.
    Raise ``InvalidBirthDateError`` on any parse failure.
    """
    if not raw:
        raise InvalidBirthDateError()
    s = raw.strip()

    # Prefer ISO 8601 (YYYY-MM-DD) - the HTML native format.
    if "-" in s and "/" not in s:
        try:
            return date.fromisoformat(s)
        except ValueError as exc:
            raise InvalidBirthDateError(
                f"Birth date is not a real calendar date ({exc}).",
            ) from exc

    # Fall back to legacy DD/MM/YYYY for backward compatibility.
    if "/" not in s:
        raise InvalidBirthDateError()
    parts = s.split("/")
    if len(parts) != 3:
        raise InvalidBirthDateError()
    try:
        dd, mm, yyyy = int(parts[0]), int(parts[1]), int(parts[2])
        return date(yyyy, mm, dd)
    except (ValueError, OverflowError) as exc:
        raise InvalidBirthDateError(f"Birth date is not a real calendar date ({exc}).") from exc


def validate_signup_password(password: str) -> None:
    """Enforce the public-signup password rules. Raise WeakPasswordError.

    Rules (owner spec):
    * Length ∈ [8, 72]
    * At least one letter [A-Za-z]
    * At least one digit [0-9]
    * Every character must be in the whitelist (letters + digits + the
      approved symbol set). Any char outside the whitelist rejected.
    """
    violations: list[str] = []

    if not password:
        raise WeakPasswordError(["Password is required."])

    if len(password) < SIGNUP_PASSWORD_MIN_LENGTH:
        violations.append(f"Password must be at least {SIGNUP_PASSWORD_MIN_LENGTH} characters.")
    if len(password) > SIGNUP_PASSWORD_MAX_LENGTH:
        violations.append(f"Password cannot exceed {SIGNUP_PASSWORD_MAX_LENGTH} characters.")
    if not _PW_HAS_LETTER.search(password):
        violations.append("Password must include a letter.")
    if not _PW_HAS_DIGIT.search(password):
        violations.append("Password must include a digit.")
    if not _PW_ALLOWED_CHARS.match(password):
        violations.append(
            f"Password contains an illegal character. Allowed symbols: {_PW_SYMBOL_WHITELIST}"
        )

    if violations:
        raise WeakPasswordError(violations)


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _generate_otp_code() -> str:
    """6-digit code, cryptographically random, leading zeros preserved."""
    n = secrets.randbelow(1_000_000)
    return f"{n:06d}"


def _hash_ip(ip: str | None) -> str | None:
    if not ip:
        return None
    return _sha256_hex(ip)[:64]


def _hash_ua(ua: str | None) -> str | None:
    if not ua:
        return None
    return _sha256_hex(ua)[:64]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def start_registration(
    db: Session,
    *,
    email: str,
    password: str,
    password_confirm: str,
    first_name: str,
    last_name: str,
    birth_date_ddmmyyyy: str,
    company_name: str | None = None,
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> dict[str, Any]:
    """Start a new signup. Return { pending_id, expires_at }.

    Two-phase commit: users row is NOT created here. Only pending_registrations.
    Sends OTP welcome email to the address on success.
    """
    email = _normalize_email(email)

    if not first_name or not first_name.strip():
        raise InvalidNameError("first_name")
    if not last_name or not last_name.strip():
        raise InvalidNameError("last_name")
    first_name = first_name.strip()[:128]
    last_name = last_name.strip()[:128]
    if company_name is not None:
        company_name = company_name.strip()[:256] or None

    if password != password_confirm:
        raise PasswordMismatchError()
    validate_signup_password(password)

    dob = _parse_birth_date(birth_date_ddmmyyyy)

    # Duplicate checks — DB will also enforce (partial UNIQUE on email
    # + application-layer users.email check), but doing the reads here
    # gives clearer error codes to the caller.
    if _user_exists(db, email):
        raise AlreadyRegisteredError()

    if _active_pending_exists(db, email):
        raise PendingSignupExistsError()

    # IP rate limit — max N registrations per IP hash per hour.
    ip_hash = _hash_ip(ip_address)
    if ip_hash and _ip_rate_exceeded(db, ip_hash):
        raise RegisterRateLimitedError(retry_after_seconds=3600)

    ua_hash = _hash_ua(user_agent)

    code = _generate_otp_code()
    code_hash = _sha256_hex(code)
    now = datetime.now(UTC)
    expires_at = now + timedelta(minutes=_otp_ttl_minutes())
    pending_id = str(uuid.uuid4())

    row = PendingRegistration(
        id=pending_id,
        org_id=signup_tenant_id(pending_id),
        email=email,
        password_hash=hash_password(password),
        first_name=first_name,
        last_name=last_name,
        birth_date=dob,
        company_name=company_name,
        code_hash=code_hash,
        code_generated_at=now,
        expires_at=expires_at,
        attempts=0,
        status=STATUS_PENDING,
        ip_hash=ip_hash,
        user_agent_hash=ua_hash,
        created_at=now,
    )
    db.add(row)
    db.commit()

    audit.record(
        db,
        kind="registration_started",
        org_id=PLATFORM_TENANT_ID,
        user_id=None,
        payload={
            "pending_id": pending_id,
            "email_domain": email.split("@", 1)[1] if "@" in email else None,
        },
        ip_address=ip_address,
        user_agent=user_agent,
    )

    # Send OTP welcome email. If SMTP fails, we roll back the pending
    # row so the user can retry — otherwise they'd be stuck on
    # "pending exists" until TTL expires.
    try:
        rendered = render_signup_email(
            first_name=first_name,
            code=code,
            ttl_min=_otp_ttl_minutes(),
        )
        sender.send(
            to_address=email,
            subject=rendered.subject,
            text_body=rendered.text,
            html_body=rendered.html,
            db=db,
        )
    except sender.SmtpRelayIndeterminateError as exc:
        # Keep the pending row. Deleting it would let the same registration
        # immediately send again even though the relay may have accepted DATA.
        audit.record(
            db,
            kind="registration_email_indeterminate",
            org_id=PLATFORM_TENANT_ID,
            user_id=None,
            payload={"pending_id": pending_id, "error": str(exc)[:512]},
            ip_address=ip_address,
            user_agent=user_agent,
        )
        raise EmailDeliveryIndeterminateError() from exc
    except Exception as exc:
        db.delete(row)
        db.commit()
        audit.record(
            db,
            kind="registration_email_failed",
            org_id=PLATFORM_TENANT_ID,
            user_id=None,
            payload={"pending_id": pending_id, "error": str(exc)[:512]},
            ip_address=ip_address,
            user_agent=user_agent,
        )
        raise EmailSendFailedError(str(exc)) from exc

    return {
        "pending_id": pending_id,
        "expires_at": expires_at.isoformat(),
        "ttl_seconds": _otp_ttl_minutes() * 60,
    }


def verify_registration(
    db: Session,
    *,
    pending_id: str,
    code: str,
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> dict[str, Any]:
    """Verify OTP + create users row + issue tokens.

    Returns { access_token, refresh_token, user } on success.
    """
    if not pending_id or not code:
        raise PendingNotFoundError()

    row: PendingRegistration | None = (
        db.query(PendingRegistration).filter(PendingRegistration.id == pending_id).one_or_none()
    )
    if row is None or row.status != STATUS_PENDING:
        raise PendingNotFoundError()

    now = datetime.now(UTC)
    if row.expires_at and row.expires_at <= now:
        row.status = STATUS_EXPIRED
        db.commit()
        raise PendingNotFoundError()

    if row.attempts >= _max_verify_attempts():
        row.status = STATUS_EXPIRED
        db.commit()
        raise MaxAttemptsReachedError()

    submitted_hash = _sha256_hex(code.strip())
    if not secrets.compare_digest(submitted_hash, row.code_hash):
        row.attempts += 1
        db.commit()
        attempts_left = _max_verify_attempts() - row.attempts
        if attempts_left <= 0:
            row.status = STATUS_EXPIRED
            db.commit()
            raise MaxAttemptsReachedError()
        audit.record(
            db,
            kind="registration_verify_failed",
            org_id=row.org_id,
            user_id=None,
            payload={"pending_id": pending_id, "attempts_left": attempts_left},
            ip_address=ip_address,
            user_agent=user_agent,
        )
        raise InvalidCodeError(attempts_left)

    # Success. Race check: has someone else registered this email
    # since we started? (Partial UNIQUE prevents duplicate pending,
    # but a completed registration could have raced.)
    if _user_exists(db, row.email):
        row.status = STATUS_EXPIRED
        db.commit()
        raise AlreadyRegisteredError()

    full_name = f"{row.first_name} {row.last_name}".strip()
    user_id = str(uuid.uuid4())

    # Computed once and used for the row, the session and the token below.
    # Not `row.org_id`: the pending row was created before this account
    # existed, so it carries the signup holding tenant, and inheriting it is
    # what put every customer into one shared scope.
    #
    # One variable rather than three call sites, because the three have to
    # agree. A token minted with one tenant and a user row written with
    # another is not a cosmetic mismatch — every authorisation check reads the
    # token, so the account would be acting inside a tenant its own row does
    # not belong to.
    org_id = personal_tenant_id(user_id)

    user = User(
        id=user_id,
        org_id=org_id,
        username=row.email,
        hashed_password=row.password_hash,
        role=ROLE_VIEWER,
        active=True,
        email=row.email,
        full_name=full_name,
        first_name=row.first_name,
        last_name=row.last_name,
        birth_date=row.birth_date,
        must_change_password=False,
        email_verified=True,
        email_verified_at=now,
    )
    db.add(user)

    from app.office.provisioning_service import provision_private_workspace

    provision_private_workspace(
        db,
        user=user,
        source="email_registration",
        correlation_ref=f"correlation:registration:{pending_id}",
        now=now,
    )

    # A brand-new personal tenant starts with the product's default cognitive
    # flags. Without this, chat is fail-closed for every new account because
    # ``youtab_chat_enabled`` defaults false and no operator has yet flipped
    # it for a tenant that did not exist a moment ago. Idempotent: an existing
    # flag row (operator-set) is left untouched.
    from app.cognitive.feature_flags import seed_flag_for_tenant

    seed_flag_for_tenant(
        db,
        tenant_id=org_id,
        flag_name="youtab_chat_enabled",
        enabled=True,
        updated_by_user_id=user_id,
    )
    seed_flag_for_tenant(
        db, tenant_id=org_id, flag_name="simorgh_inference_enabled",
        enabled=True, updated_by_user_id=user_id,
    )

    row.status = STATUS_VERIFIED
    row.verified_at = now
    audit.record(
        db,
        kind="user_registered",
        org_id=org_id,
        user_id=user_id,
        payload={
            "pending_id": pending_id,
            "email_domain": row.email.split("@", 1)[1] if "@" in row.email else None,
            "signup_source": "public_web",
        },
        ip_address=ip_address,
        user_agent=user_agent,
        commit=False,
    )
    db.commit()

    # Issue first device session + access token. Multi-device: future
    # logins from other devices (B.3) will add additional rows to
    # user_sessions without touching this one.
    refresh_token, session_row = sessions.issue(
        db,
        user_id=user_id,
        org_id=org_id,
        ip_address=ip_address,
        user_agent=user_agent,
    )
    access_token, _access_expires_at = create_access_token(
        user_id=user_id,
        username=row.email,
        role=ROLE_VIEWER,
        tenant_id=org_id,
        session_id=session_row.id,
    )

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "user": {
            "id": user_id,
            "email": row.email,
            "first_name": row.first_name,
            "last_name": row.last_name,
            # The account's tenant, not the pending row's. These have to agree
            # with the token issued above, or the client is told it belongs to
            # one tenant while every request it makes acts inside another.
            "org_id": org_id,
            "role": ROLE_VIEWER,
        },
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _user_exists(db: Session, email: str) -> bool:
    """True if any users row (any tenant) matches this email."""
    return db.query(User.id).filter(User.email == email).first() is not None


def _active_pending_exists(db: Session, email: str) -> bool:
    return (
        db.query(PendingRegistration.id)
        .filter(
            PendingRegistration.email == email,
            PendingRegistration.status == STATUS_PENDING,
        )
        .first()
        is not None
    )


def _ip_rate_exceeded(db: Session, ip_hash: str) -> bool:
    """True if the IP has started more than N pending signups in the last hour."""
    since = datetime.now(UTC) - timedelta(hours=1)
    count = (
        db.query(PendingRegistration.id)
        .filter(
            PendingRegistration.ip_hash == ip_hash,
            PendingRegistration.created_at >= since,
        )
        .count()
    )
    return count >= _max_register_per_ip_hour()


__all__ = [
    "AlreadyRegisteredError",
    "EmailDeliveryIndeterminateError",
    "EmailSendFailedError",
    "InvalidBirthDateError",
    "InvalidCodeError",
    "InvalidEmailError",
    "InvalidNameError",
    "MaxAttemptsReachedError",
    "PasswordMismatchError",
    "PendingNotFoundError",
    "PendingSignupExistsError",
    "RegisterError",
    "RegisterRateLimitedError",
    "WeakPasswordError",
    "start_registration",
    "validate_signup_password",
    "verify_registration",
]
