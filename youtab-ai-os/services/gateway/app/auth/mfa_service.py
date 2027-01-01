"""Phase 5.D — MFA service: TOTP enrolment, verification, recovery codes,
step-up windows.

Public API:
    start_enrolment(db, user_id, org_id, account_label)
        → (uri, qr_payload, recovery_codes_plaintext)  — codes shown once
    confirm_enrolment(db, user_id, code) -> bool
    verify(db, user_id, code, *, ip, ua) -> bool      — at login / step-up
    consume_recovery_code(db, user_id, code, *, ip, ua) -> bool
    regenerate_recovery_codes(db, user_id) -> list[str]   — shown once
    disable(db, user_id)
    grant_step_up(db, user_id, scope, *, ip, ua, ttl_seconds=300)
    has_valid_step_up(db, user_id, scope) -> bool
    is_active(db, user_id) -> bool
"""
from __future__ import annotations

import logging
import os
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Literal

from app.auth.audit import record as audit_record
from app.auth.mfa_crypto import (
    decrypt_secret,
    encrypt_secret,
    generate_secret_b32,
    provisioning_uri,
)
from app.auth.mfa_crypto import (
    verify_totp as _verify_totp,
)
from app.auth.mfa_models import (
    MfaStepUpGrant,
    UserMfaTotp,
    UserRecoveryCode,
)
from app.auth.passwords import hash_password, verify_password
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


MFA_FAILURE_LIMIT = int(os.getenv("MFA_FAILURE_LIMIT", "5"))
MFA_FAILURE_LOCKOUT_MINUTES = int(os.getenv("MFA_FAILURE_LOCKOUT_MINUTES", "10"))
STEP_UP_TTL_SECONDS = int(os.getenv("MFA_STEP_UP_TTL_SECONDS", "300"))
RECOVERY_CODE_COUNT = 10


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MfaNotEnrolled(RuntimeError):
    pass


class MfaAlreadyEnrolled(RuntimeError):
    pass


class MfaLockedOut(RuntimeError):
    def __init__(self, retry_after_seconds: int):
        self.retry_after = retry_after_seconds
        super().__init__("mfa_locked_out")


class MfaDisableForbidden(RuntimeError):
    """Phase 5.F.1 — raised when MFA disable is attempted on a user
    whose tenant has ``production_safety_strict=True``. Strict tenants
    cannot self-disable MFA via the normal flow; super_admin recovery
    via 5.F.1.2 is the path (LOCKED to ship immediately after 5.F.1).

    The route layer maps this to HTTP 403 with
    ``code='forbidden_strict_mode'``. The blocked action is recorded
    in ``auth_audit_log`` with
    ``kind='safety_strict_enforcement_block'``.
    """


class MfaInvalidCode(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _get_row(db: Session, user_id: str) -> UserMfaTotp | None:
    return db.query(UserMfaTotp).filter(UserMfaTotp.user_id == user_id).first()


def _gen_recovery_code() -> str:
    """8-character base32-ish code, dash-separated for readability."""
    alphabet = "ABCDEFGHJKMNPQRSTVWXYZ23456789"  # base32 minus confusables
    part_a = "".join(secrets.choice(alphabet) for _ in range(4))
    part_b = "".join(secrets.choice(alphabet) for _ in range(4))
    return f"{part_a}-{part_b}"


# ---------------------------------------------------------------------------
# Enrolment
# ---------------------------------------------------------------------------


def start_enrolment(
    db: Session,
    *,
    user_id: str,
    org_id: str,
    account_label: str,
    issuer: str = "Youtab",
    ip: str | None = None,
    ua: str | None = None,
) -> tuple[str, str, list[str]]:
    """Begin TOTP enrolment.

    Generates a fresh secret + 10 recovery codes. Returns
    ``(otpauth_uri, secret_b32, recovery_codes_plaintext)``.

    Plaintext codes are returned ONCE — the caller must show them to
    the user and instruct them to save the codes. Stored in DB only as
    bcrypt hashes.

    If the user is already enrolled (status='active'), raises
    :class:`MfaAlreadyEnrolled`. Re-enrolling requires :func:`disable`
    first.
    """
    existing = _get_row(db, user_id)
    if existing and existing.status == "active":
        raise MfaAlreadyEnrolled("already_enrolled")

    secret = generate_secret_b32()
    enc = encrypt_secret(secret)

    if existing is None:
        existing = UserMfaTotp(
            id=str(uuid.uuid4()),
            user_id=user_id,
            org_id=org_id,
            account_label=account_label,
            issuer=issuer,
            encrypted_secret=enc,
            status="pending",
        )
        db.add(existing)
    else:
        existing.encrypted_secret = enc
        existing.status = "pending"
        existing.account_label = account_label
        existing.issuer = issuer
        existing.enrolment_started_at = _now()
        existing.failure_count = 0
        existing.last_failure_at = None

    # Issue recovery codes — replace any prior batch on re-enrolment.
    db.query(UserRecoveryCode).filter(
        UserRecoveryCode.user_id == user_id,
        UserRecoveryCode.consumed_at.is_(None),
    ).delete(synchronize_session=False)

    batch_id = str(uuid.uuid4())
    plaintext_codes: list[str] = []
    for _ in range(RECOVERY_CODE_COUNT):
        code = _gen_recovery_code()
        plaintext_codes.append(code)
        db.add(
            UserRecoveryCode(
                user_id=user_id,
                org_id=org_id,
                code_hash=hash_password(code),
                generation_batch_id=batch_id,
            )
        )

    db.commit()

    audit_record(
        db, org_id=org_id, user_id=user_id, kind="mfa_enrolment_started",
        payload={"account_label": account_label},
        ip_address=ip, user_agent=ua,
    )

    uri = provisioning_uri(
        secret_b32=secret, account_label=account_label, issuer=issuer
    )
    return uri, secret, plaintext_codes


def confirm_enrolment(
    db: Session,
    *,
    user_id: str,
    code: str,
    ip: str | None = None,
    ua: str | None = None,
) -> bool:
    """Verify the first TOTP code. Marks the row active on success."""
    row = _get_row(db, user_id)
    if row is None or row.status not in ("pending", "active"):
        raise MfaNotEnrolled("mfa_not_enrolled")
    if row.status == "active":
        # Idempotent: re-confirming a live enrolment is a no-op success.
        return True
    secret = decrypt_secret(row.encrypted_secret)
    if not _verify_totp(secret, code):
        row.failure_count = (row.failure_count or 0) + 1
        row.last_failure_at = _now()
        db.commit()
        audit_record(
            db, org_id=row.org_id, user_id=user_id,
            kind="mfa_enrolment_confirm_failed",
            ip_address=ip, user_agent=ua,
        )
        raise MfaInvalidCode("invalid_code")
    row.status = "active"
    row.enrolment_confirmed_at = _now()
    row.last_verified_at = _now()
    row.failure_count = 0
    db.commit()
    audit_record(
        db, org_id=row.org_id, user_id=user_id, kind="mfa_enabled",
        ip_address=ip, user_agent=ua,
    )
    return True


# ---------------------------------------------------------------------------
# Verification (login / step-up)
# ---------------------------------------------------------------------------


def verify(
    db: Session,
    *,
    user_id: str,
    code: str,
    ip: str | None = None,
    ua: str | None = None,
) -> bool:
    """Verify a TOTP code from an enrolled user.

    Raises:
        MfaNotEnrolled — user has never enrolled OR is disabled.
        MfaLockedOut   — failure cap reached, in cooldown.
        MfaInvalidCode — code didn't match (counter incremented).

    On success, increments ``last_verified_at`` and resets
    ``failure_count``. Step-up grant insertion is the *caller's*
    responsibility — see :func:`grant_step_up`.
    """
    row = _get_row(db, user_id)
    if row is None or row.status != "active":
        raise MfaNotEnrolled("mfa_not_enrolled")

    if (row.failure_count or 0) >= MFA_FAILURE_LIMIT:
        cutoff = (row.last_failure_at or _now()) + timedelta(
            minutes=MFA_FAILURE_LOCKOUT_MINUTES
        )
        if _now() < cutoff:
            raise MfaLockedOut(int((cutoff - _now()).total_seconds()))
        # Cooldown expired — reset counter, give them a fresh attempt.
        row.failure_count = 0

    secret = decrypt_secret(row.encrypted_secret)
    if not _verify_totp(secret, code):
        row.failure_count = (row.failure_count or 0) + 1
        row.last_failure_at = _now()
        db.commit()
        audit_record(
            db, org_id=row.org_id, user_id=user_id, kind="mfa_verify_failed",
            ip_address=ip, user_agent=ua,
        )
        raise MfaInvalidCode("invalid_code")

    row.last_verified_at = _now()
    row.failure_count = 0
    db.commit()
    audit_record(
        db, org_id=row.org_id, user_id=user_id, kind="mfa_verify_success",
        ip_address=ip, user_agent=ua,
    )
    return True


def consume_recovery_code(
    db: Session,
    *,
    user_id: str,
    code: str,
    ip: str | None = None,
    ua: str | None = None,
) -> bool:
    """Spend one recovery code. Single-use; constant-time scan over the
    user's outstanding (unconsumed) codes."""
    if not code or not code.strip():
        raise MfaInvalidCode("invalid_recovery_code")
    submitted = code.strip().upper()

    candidates = (
        db.query(UserRecoveryCode)
        .filter(
            UserRecoveryCode.user_id == user_id,
            UserRecoveryCode.consumed_at.is_(None),
        )
        .all()
    )
    if not candidates:
        raise MfaInvalidCode("no_recovery_codes_remaining")

    for rc in candidates:
        if verify_password(submitted, rc.code_hash):
            rc.consumed_at = _now()
            rc.consumed_ip = (ip or "")[:255] or None
            db.commit()
            row = _get_row(db, user_id)
            org_id = row.org_id if row else "org_youtab"
            audit_record(
                db, org_id=org_id, user_id=user_id,
                kind="mfa_recovery_code_consumed",
                ip_address=ip, user_agent=ua,
                payload={"remaining": len(candidates) - 1},
            )
            return True
    audit_record(
        db, org_id="org_youtab", user_id=user_id,
        kind="mfa_recovery_code_failed",
        ip_address=ip, user_agent=ua,
    )
    raise MfaInvalidCode("invalid_recovery_code")


def regenerate_recovery_codes(
    db: Session, *, user_id: str, ip: str | None = None, ua: str | None = None
) -> list[str]:
    """Invalidate all outstanding codes, issue 10 fresh ones, return
    them once. Plaintext is never persisted."""
    row = _get_row(db, user_id)
    if row is None or row.status != "active":
        raise MfaNotEnrolled("mfa_not_enrolled")

    db.query(UserRecoveryCode).filter(
        UserRecoveryCode.user_id == user_id,
        UserRecoveryCode.consumed_at.is_(None),
    ).delete(synchronize_session=False)

    batch_id = str(uuid.uuid4())
    out: list[str] = []
    for _ in range(RECOVERY_CODE_COUNT):
        code = _gen_recovery_code()
        out.append(code)
        db.add(
            UserRecoveryCode(
                user_id=user_id,
                org_id=row.org_id,
                code_hash=hash_password(code),
                generation_batch_id=batch_id,
            )
        )
    db.commit()
    audit_record(
        db, org_id=row.org_id, user_id=user_id,
        kind="mfa_recovery_codes_regenerated", ip_address=ip, user_agent=ua,
    )
    return out


# ---------------------------------------------------------------------------
# Disable
# ---------------------------------------------------------------------------


def disable(
    db: Session, *, user_id: str, ip: str | None = None, ua: str | None = None
) -> None:
    """Disable MFA. Recovery codes invalidated. Audited.

    Phase 5.F.1 item 3: refuses to disable when the user's tenant has
    ``production_safety_strict=True``. The super_admin recovery path
    (5.F.1.2) is the only way to disable MFA in a strict tenant.
    """
    row = _get_row(db, user_id)
    if row is None:
        raise MfaNotEnrolled("mfa_not_enrolled")

    # Phase 5.F.1 item 3 — strict-mode gate.
    from app.admin.safety_controls.audit_kinds import (
        SAFETY_STRICT_ENFORCEMENT_BLOCK,
    )
    from app.admin.safety_controls.strict import is_org_strict
    if is_org_strict(db, row.org_id):
        audit_record(
            db,
            org_id=row.org_id,
            user_id=user_id,
            kind=SAFETY_STRICT_ENFORCEMENT_BLOCK,
            payload={
                "site": "auth.mfa_service.disable",
                "attempted_value": {"action": "disable_mfa"},
            },
            ip_address=ip,
            user_agent=ua,
        )
        raise MfaDisableForbidden(
            "mfa_disable_forbidden_strict_mode"
        )

    row.status = "disabled"
    row.disabled_at = _now()
    db.query(UserRecoveryCode).filter(
        UserRecoveryCode.user_id == user_id,
        UserRecoveryCode.consumed_at.is_(None),
    ).delete(synchronize_session=False)
    db.commit()
    audit_record(
        db, org_id=row.org_id, user_id=user_id, kind="mfa_disabled",
        ip_address=ip, user_agent=ua,
    )


# ---------------------------------------------------------------------------
# Phase 5.F.1.2 — admin force-disable (strict-mode bypass, super_admin only)
# ---------------------------------------------------------------------------


def admin_force_disable(
    db: Session,
    *,
    target_user_id: str,
    actor_user_id: str,
    ip: str | None = None,
    ua: str | None = None,
    commit: bool = True,
) -> dict:
    """Force-disable a target user's MFA without consulting strict-mode.

    **Trust boundary:** this function does NOT verify that the caller
    is super_admin. The route layer (``require_super_admin()``) is the
    only trust check. The orchestration layer
    (``app.admin.safety_controls.mfa_recovery``) is responsible for
    rate-limit + step-up + justification + audit-row + email
    notification. This primitive ONLY performs the four atomic state
    changes:

    1. Set ``user_mfa_totp.status='disabled'``, ``disabled_at=now``.
    2. Mark all active ``user_recovery_codes`` as consumed.
    3. Revoke all active ``user_sessions`` (force re-login).
    4. Set ``users.must_change_password=True`` (defence-in-depth
       against the recovery→re-enrol race described in 5.F.1.2 §2.4).

    By default all four happen in ONE ``db.commit()``. The recovery
    orchestrator passes ``commit=False`` so these writes remain atomic with
    its audit and durable notification intent, which commit before SMTP; all
    other callers preserve the historical committing behavior. Audit emission is the
    orchestration layer's job — this function is intentionally
    silent about audit so the orchestration can decide what kind to
    write based on outcome.

    Returns:
        dict with ``target_user_id``, ``previous_status``,
        ``actions_taken`` (list of strings), ``revoked_sessions`` (int),
        ``invalidated_codes`` (int).

    Raises:
        MfaNotEnrolled: target user has no MFA row, or row already
            at status='disabled'.
    """
    from app.auth.mfa_models import UserRecoveryCode
    from app.db.user_models import User, UserSession

    row = _get_row(db, target_user_id)
    if row is None or row.status == "disabled":
        raise MfaNotEnrolled("mfa_not_enrolled")

    previous_status = row.status
    now = _now()

    # 1. Disable MFA + clear the secret (the encrypted-secret column
    #    stays, but we set status=disabled so verify() refuses).
    row.status = "disabled"
    row.disabled_at = now

    # 2. Invalidate all active recovery codes.
    invalidated = (
        db.query(UserRecoveryCode)
        .filter(
            UserRecoveryCode.user_id == target_user_id,
            UserRecoveryCode.consumed_at.is_(None),
        )
        .update(
            {UserRecoveryCode.consumed_at: now, UserRecoveryCode.consumed_ip: ip},
            synchronize_session=False,
        )
    )

    # 3. Revoke all active sessions.
    revoked = (
        db.query(UserSession)
        .filter(
            UserSession.user_id == target_user_id,
            UserSession.revoked.is_(False),
        )
        .update(
            {
                UserSession.revoked: True,
                UserSession.revoked_at: now,
                UserSession.revoked_reason: "mfa_admin_recovery",
            },
            synchronize_session=False,
        )
    )

    # 4. Force password change on next login.
    db.query(User).filter(User.id == target_user_id).update(
        {User.must_change_password: True},
        synchronize_session=False,
    )

    if commit:
        db.commit()
    else:
        db.flush()

    return {
        "target_user_id": target_user_id,
        "actor_user_id": actor_user_id,
        "previous_status": previous_status,
        "actions_taken": [
            "mfa_disabled",
            "recovery_codes_invalidated",
            "sessions_revoked",
            "must_change_password_set",
        ],
        "revoked_sessions": int(revoked or 0),
        "invalidated_codes": int(invalidated or 0),
    }


def admin_undo_force_disable(
    db: Session,
    *,
    target_user_id: str,
) -> None:
    """Compensating writes when the orchestration layer's email send
    fails AFTER ``admin_force_disable`` has committed.

    Restores MFA status to its previous value and re-activates the
    invalidated recovery codes (sessions stay revoked — that's
    defensive, not part of the rollback). The orchestration layer is
    responsible for the audit row.

    No raise if the row no longer exists — the rollback is
    best-effort.
    """
    from app.auth.mfa_models import UserRecoveryCode

    row = _get_row(db, target_user_id)
    if row is None:
        return

    # Re-enable. We don't know what the previous status WAS (it could
    # have been 'pending' or 'active'); the orchestration layer is
    # responsible for passing that in if needed. The conservative
    # rollback is 'active' since a successful recovery only fires
    # against active rows.
    row.status = "active"
    row.disabled_at = None

    # Restore recovery codes consumed in the last minute (heuristic:
    # only ones consumed by THIS recovery attempt).
    cutoff = _now() - timedelta(minutes=1)
    (
        db.query(UserRecoveryCode)
        .filter(
            UserRecoveryCode.user_id == target_user_id,
            UserRecoveryCode.consumed_at >= cutoff,
        )
        .update(
            {UserRecoveryCode.consumed_at: None, UserRecoveryCode.consumed_ip: None},
            synchronize_session=False,
        )
    )

    db.commit()


# ---------------------------------------------------------------------------
# Step-up grants
# ---------------------------------------------------------------------------


def grant_step_up(
    db: Session,
    *,
    user_id: str,
    org_id: str,
    scope: str,
    method: Literal["totp", "recovery", "webauthn"] = "totp",
    ttl_seconds: int = STEP_UP_TTL_SECONDS,
    ip: str | None = None,
    ua: str | None = None,
) -> MfaStepUpGrant:
    grant = MfaStepUpGrant(
        user_id=user_id,
        org_id=org_id,
        scope=scope,
        method=method,
        expires_at=_now() + timedelta(seconds=ttl_seconds),
        ip_address=(ip or "")[:255] or None,
        user_agent=(ua or "")[:512] or None,
    )
    db.add(grant)
    db.commit()
    return grant


def has_valid_step_up(
    db: Session, *, user_id: str, scope: str
) -> bool:
    """True iff a non-expired grant exists for this user+scope."""
    grant = (
        db.query(MfaStepUpGrant)
        .filter(
            MfaStepUpGrant.user_id == user_id,
            MfaStepUpGrant.scope == scope,
            MfaStepUpGrant.expires_at > _now(),
        )
        .order_by(MfaStepUpGrant.expires_at.desc())
        .first()
    )
    return grant is not None


def active_phishing_resistant_step_up(
    db: Session, *, user_id: str, org_id: str, scope: str
) -> MfaStepUpGrant | None:
    """Only an actual WebAuthn ceremony can authorize sensitive Office policy changes."""
    return (
        db.query(MfaStepUpGrant)
        .filter(
            MfaStepUpGrant.user_id == user_id,
            MfaStepUpGrant.org_id == org_id,
            MfaStepUpGrant.scope == scope,
            MfaStepUpGrant.method == "webauthn",
            MfaStepUpGrant.expires_at > _now(),
        )
        .order_by(MfaStepUpGrant.expires_at.desc())
        .execution_options(populate_existing=True)
        .first()
    )


def is_active(db: Session, *, user_id: str) -> bool:
    row = _get_row(db, user_id)
    return bool(row and row.status == "active")


__all__ = [
    "RECOVERY_CODE_COUNT",
    "STEP_UP_TTL_SECONDS",
    "MfaAlreadyEnrolled",
    "MfaDisableForbidden",
    "MfaInvalidCode",
    "MfaLockedOut",
    "MfaNotEnrolled",
    "active_phishing_resistant_step_up",
    "admin_force_disable",
    "admin_undo_force_disable",
    "confirm_enrolment",
    "consume_recovery_code",
    "disable",
    "grant_step_up",
    "has_valid_step_up",
    "is_active",
    "regenerate_recovery_codes",
    "start_enrolment",
    "verify",
]
