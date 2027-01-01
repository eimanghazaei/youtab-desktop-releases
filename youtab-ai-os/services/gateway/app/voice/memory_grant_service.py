"""Transactional personal controls for the independent Voice Memory ledger."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from app.auth.audit import record as record_auth_audit
from app.db.user_models import User
from app.voice.memory_grant_models import VOICE_MEMORY_CAPABILITY, VoiceMemoryGrantLedger
from sqlalchemy import func
from sqlalchemy.orm import Session


class VoiceMemoryGrantPrincipalError(RuntimeError):
    """The authenticated principal no longer exists in the exact tenant."""


@dataclass(frozen=True, slots=True)
class VoiceMemoryGrantStatus:
    enabled: bool
    capability: str = VOICE_MEMORY_CAPABILITY
    grant_epoch: int | None = None
    expires_at: datetime | None = None
    revoked_at: datetime | None = None
    changed: bool = False


def _aware(value: datetime | None) -> datetime | None:
    if value is None or value.tzinfo is not None:
        return value
    return value.replace(tzinfo=UTC)


def _status(
    row: VoiceMemoryGrantLedger | None, *, now: datetime, changed: bool = False
) -> VoiceMemoryGrantStatus:
    if row is None:
        return VoiceMemoryGrantStatus(enabled=False, changed=changed)
    expires_at = _aware(row.expires_at)
    revoked_at = _aware(row.revoked_at)
    enabled = revoked_at is None and (expires_at is None or expires_at > now)
    return VoiceMemoryGrantStatus(
        enabled=enabled,
        grant_epoch=row.grant_epoch,
        expires_at=expires_at,
        revoked_at=revoked_at,
        changed=changed,
    )


def read_personal_voice_memory_grant(
    db: Session, *, tenant_id: str, user_id: str, now: datetime | None = None
) -> VoiceMemoryGrantStatus:
    """Read only this authenticated principal's latest retained ledger row."""

    current_time = now or datetime.now(UTC)
    row = (
        db.query(VoiceMemoryGrantLedger)
        .filter(
            VoiceMemoryGrantLedger.tenant_id == tenant_id,
            VoiceMemoryGrantLedger.user_id == user_id,
            VoiceMemoryGrantLedger.capability == VOICE_MEMORY_CAPABILITY,
        )
        .order_by(VoiceMemoryGrantLedger.grant_epoch.desc())
        .first()
    )
    return _status(row, now=current_time)


def _lock_exact_principal(db: Session, *, tenant_id: str, user_id: str) -> None:
    # The existing user row is the serialization point even before a first
    # grant exists. That makes max(epoch)+1 monotonic under concurrent enables.
    principal = (
        db.query(User.id)
        .filter(User.id == user_id, User.org_id == tenant_id, User.active.is_(True))
        .with_for_update()
        .one_or_none()
    )
    if principal is None:
        raise VoiceMemoryGrantPrincipalError("voice_memory_principal_not_active")


def enable_personal_voice_memory(
    db: Session,
    *,
    tenant_id: str,
    user_id: str,
    expires_at: datetime | None,
    request_id: str | None,
    ip_address: str | None,
    user_agent: str | None,
    now: datetime | None = None,
) -> VoiceMemoryGrantStatus:
    """Issue a new epoch and atomically retain audit evidence."""

    current_time = now or datetime.now(UTC)
    normalized_expiry = _aware(expires_at)
    if normalized_expiry is not None and normalized_expiry <= current_time:
        raise ValueError("voice_memory_grant_expiry_must_be_future")

    _lock_exact_principal(db, tenant_id=tenant_id, user_id=user_id)
    latest_epoch = (
        db.query(func.max(VoiceMemoryGrantLedger.grant_epoch))
        .filter(
            VoiceMemoryGrantLedger.tenant_id == tenant_id,
            VoiceMemoryGrantLedger.user_id == user_id,
            VoiceMemoryGrantLedger.capability == VOICE_MEMORY_CAPABILITY,
        )
        .scalar()
        or 0
    )
    previous = (
        db.query(VoiceMemoryGrantLedger)
        .filter(
            VoiceMemoryGrantLedger.tenant_id == tenant_id,
            VoiceMemoryGrantLedger.user_id == user_id,
            VoiceMemoryGrantLedger.capability == VOICE_MEMORY_CAPABILITY,
            VoiceMemoryGrantLedger.revoked_at.is_(None),
        )
        .with_for_update()
        .one_or_none()
    )
    if previous is not None:
        previous.revoked_at = current_time
        previous.revoked_by_user_id = user_id
        record_auth_audit(
            db,
            kind="voice_memory_grant_revoked",
            org_id=tenant_id,
            user_id=user_id,
            actor_user_id=user_id,
            payload={
                "grant_id": previous.id,
                "capability": VOICE_MEMORY_CAPABILITY,
                "grant_epoch": previous.grant_epoch,
                "reason": "superseded_by_explicit_enable",
            },
            ip_address=ip_address,
            user_agent=user_agent,
            request_id=request_id,
            commit=False,
            strict=True,
        )
    row = VoiceMemoryGrantLedger(
        id=str(uuid4()),
        tenant_id=tenant_id,
        user_id=user_id,
        capability=VOICE_MEMORY_CAPABILITY,
        grant_epoch=int(latest_epoch) + 1,
        issued_at=current_time,
        expires_at=normalized_expiry,
        issued_by_user_id=user_id,
    )
    db.add(row)
    record_auth_audit(
        db,
        kind="voice_memory_grant_issued",
        org_id=tenant_id,
        user_id=user_id,
        actor_user_id=user_id,
        payload={
            "grant_id": row.id,
            "capability": VOICE_MEMORY_CAPABILITY,
            "grant_epoch": row.grant_epoch,
            "expires_at": normalized_expiry.isoformat() if normalized_expiry else None,
        },
        ip_address=ip_address,
        user_agent=user_agent,
        request_id=request_id,
        commit=False,
        strict=True,
    )
    db.commit()
    return _status(row, now=current_time, changed=True)


def revoke_personal_voice_memory(
    db: Session,
    *,
    tenant_id: str,
    user_id: str,
    request_id: str | None,
    ip_address: str | None,
    user_agent: str | None,
    now: datetime | None = None,
) -> VoiceMemoryGrantStatus:
    """Close current authority without deleting any grant or stored Memory."""

    current_time = now or datetime.now(UTC)
    _lock_exact_principal(db, tenant_id=tenant_id, user_id=user_id)
    row = (
        db.query(VoiceMemoryGrantLedger)
        .filter(
            VoiceMemoryGrantLedger.tenant_id == tenant_id,
            VoiceMemoryGrantLedger.user_id == user_id,
            VoiceMemoryGrantLedger.capability == VOICE_MEMORY_CAPABILITY,
            VoiceMemoryGrantLedger.revoked_at.is_(None),
        )
        .order_by(VoiceMemoryGrantLedger.grant_epoch.desc())
        .with_for_update()
        .one_or_none()
    )
    if row is None:
        db.rollback()
        return read_personal_voice_memory_grant(
            db, tenant_id=tenant_id, user_id=user_id, now=current_time
        )

    row.revoked_at = current_time
    row.revoked_by_user_id = user_id
    record_auth_audit(
        db,
        kind="voice_memory_grant_revoked",
        org_id=tenant_id,
        user_id=user_id,
        actor_user_id=user_id,
        payload={
            "grant_id": row.id,
            "capability": VOICE_MEMORY_CAPABILITY,
            "grant_epoch": row.grant_epoch,
        },
        ip_address=ip_address,
        user_agent=user_agent,
        request_id=request_id,
        commit=False,
        strict=True,
    )
    db.commit()
    return _status(row, now=current_time, changed=True)


__all__ = [
    "VoiceMemoryGrantPrincipalError",
    "VoiceMemoryGrantStatus",
    "enable_personal_voice_memory",
    "read_personal_voice_memory_grant",
    "revoke_personal_voice_memory",
]
