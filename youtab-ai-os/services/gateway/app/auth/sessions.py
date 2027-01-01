"""Session (refresh-token) lifecycle (Phase 5.0).

A session = one row in ``user_sessions`` keyed by the SHA-256 hash of
its refresh token. Operations:

- :func:`issue` — create a session, store the hash, return the plaintext.
- :func:`verify` — look up by hash, check unrevoked + unexpired.
- :func:`revoke` — flip ``revoked=True`` on one session.
- :func:`revoke_all_for_user` — log a user out everywhere (password
  change, admin action, suspected compromise).
- :func:`rotate` — atomic refresh: revoke the presented token, issue a
  fresh one. Prevents replay if the old token leaked.
"""
from __future__ import annotations

import uuid
from datetime import UTC, datetime

from app.auth.tokens import generate_refresh_token, hash_refresh_token
from app.db.user_models import UserSession
from sqlalchemy import select
from sqlalchemy.orm import Session


def issue(
    db: Session,
    *,
    user_id: str,
    org_id: str,
    ip_address: str | None = None,
    user_agent: str | None = None,
    device_label: str | None = None,
    commit: bool = True,
) -> tuple[str, UserSession]:
    """Create a session, return (plaintext_refresh_token, session_row)."""
    raw, token_hash, expires_at = generate_refresh_token()
    row = UserSession(
        id=str(uuid.uuid4()),
        user_id=user_id,
        org_id=org_id,
        refresh_token_hash=token_hash,
        expires_at=expires_at,
        ip_address=(ip_address or "")[:255] or None,
        user_agent=(user_agent or "")[:512] or None,
        device_label=device_label,
    )
    db.add(row)
    if commit:
        db.commit()
        db.refresh(row)
    return raw, row


def verify(db: Session, refresh_token: str) -> UserSession | None:
    """Return the session row if the token is valid AND unrevoked AND unexpired."""
    if not refresh_token:
        return None
    token_hash = hash_refresh_token(refresh_token)
    row = (
        db.query(UserSession)
        .filter(UserSession.refresh_token_hash == token_hash)
        .first()
    )
    if row is None:
        return None
    if row.revoked:
        return None
    expires_at = row.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    if expires_at <= datetime.now(UTC):
        return None
    return row


def active_by_id(db: Session, session_id: str) -> UserSession | None:
    """Resolve the existing session authority for a short-lived resource token."""
    if not session_id:
        return None
    row = db.scalar(
        select(UserSession).where(UserSession.id == session_id).execution_options(populate_existing=True)
    )
    if row is None or row.revoked:
        return None
    expires_at = row.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    if expires_at <= datetime.now(UTC):
        return None
    return row


def revoke(
    db: Session,
    session_row: UserSession,
    *,
    reason: str = "user_logout",
    commit: bool = True,
) -> None:
    """Mark one session revoked. Idempotent."""
    if session_row.revoked:
        return
    session_row.revoked = True
    session_row.revoked_at = datetime.now(UTC)
    session_row.revoked_reason = reason
    if commit:
        db.commit()


def revoke_all_for_user(
    db: Session, *, user_id: str, reason: str, commit: bool = True
) -> int:
    """Revoke every active session for the user. Returns the count revoked.

    Use cases: password change, admin force-logout, suspected compromise.
    """
    rows = (
        db.query(UserSession)
        .filter(UserSession.user_id == user_id, UserSession.revoked.is_(False))
        .all()
    )
    now = datetime.now(UTC)
    for r in rows:
        r.revoked = True
        r.revoked_at = now
        r.revoked_reason = reason
    if commit:
        db.commit()
    return len(rows)


def touch(db: Session, session_row: UserSession, *, commit: bool = True) -> None:
    """Stamp ``last_used_at`` — called on every successful refresh."""
    session_row.last_used_at = datetime.now(UTC)
    if commit:
        db.commit()


def rotate(
    db: Session,
    old_session: UserSession,
    *,
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> tuple[str, UserSession]:
    """Refresh-token rotation: revoke old, issue new, atomic.

    Mitigates token theft — if an attacker uses a stolen refresh token,
    the legitimate user's next refresh fails (token already rotated),
    surfacing the compromise to the user immediately.
    """
    revoke(db, old_session, reason="rotated", commit=False)
    raw, new_row = issue(
        db,
        user_id=old_session.user_id,
        org_id=old_session.org_id,
        ip_address=ip_address,
        user_agent=user_agent,
        device_label=old_session.device_label,
        commit=False,
    )
    db.commit()
    db.refresh(new_row)
    return raw, new_row
