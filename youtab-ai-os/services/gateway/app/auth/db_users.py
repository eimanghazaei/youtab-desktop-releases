"""DB-backed user lookup + CRUD (Phase 5.0).

Replaces the in-memory ``USERS`` dict. Every operation is multi-tenant
aware. Three lookup patterns:

- :func:`find_by_username` — login flow. Tenant resolution can come
  from a header (``X-Tenant-ID``) or fall back to the platform default;
  for the bootstrap admin we look up across all tenants.
- :func:`get_by_id` — JWT decode flow. ``sub`` claim → User row.
- :func:`require_active` — guard against deactivated / locked users
  whose token is still valid.

Mutations:

- :func:`create_user` — admin creates a user. Hashes the password,
  forces ``must_change_password=True`` so the user picks their own on
  first login.
- :func:`change_password` — user picks a new password. Validates
  against the policy; revokes all other sessions on success.
- :func:`deactivate_user` / :func:`reactivate_user` — soft-delete /
  restore.
- :func:`change_role` — RBAC edit.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from app.auth import audit, lockout, sessions
from app.auth.passwords import (
    PolicyViolation,
    hash_password,
    needs_rehash,
    validate_policy,
)
from app.db.user_models import (
    PLATFORM_TENANT_ID,
    VALID_ROLES,
    User,
)
from sqlalchemy.orm import Session

# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def find_by_username(db: Session, *, username: str, tenant_id: str | None = None) -> User | None:
    """Locate an active user by username, optionally scoped to a tenant.

    When ``tenant_id`` is None we look in ``PLATFORM_TENANT_ID`` first
    (super_admin namespace), then fall through to any tenant. This makes
    the bootstrap super_admin findable without the caller needing to
    know which tenant slot it lives in.
    """
    if not username:
        return None
    q = db.query(User).filter(User.username == username, User.active.is_(True))
    if tenant_id is not None:
        return q.filter(User.org_id == tenant_id).first()
    # No tenant scope: prefer platform admin, fall back to any.
    platform_hit = q.filter(User.org_id == PLATFORM_TENANT_ID).first()
    return platform_hit or q.first()


def get_by_id(db: Session, user_id: str) -> User | None:
    if not user_id:
        return None
    return db.query(User).filter(User.id == user_id).first()


def require_active(user: User | None) -> User | None:
    """Return the user only if they're active. None if deactivated."""
    if user is None or not user.active:
        return None
    return user


# ---------------------------------------------------------------------------
# Mutations
# ---------------------------------------------------------------------------


class PasswordPolicyError(ValueError):
    """Raised when a password fails the policy. Carries the violations."""

    def __init__(self, violations: list[PolicyViolation]) -> None:
        self.violations = violations
        super().__init__(", ".join(v.code for v in violations))


def create_user(
    db: Session,
    *,
    tenant_id: str,
    username: str,
    email: str | None,
    password: str,
    role: str,
    full_name: str | None = None,
    must_change_password: bool = True,
    created_by_user_id: str | None = None,
    audit_ctx: dict[str, Any] | None = None,
    permissions: list[str] | None = None,
) -> User:
    """Create a new user. Hashes the password; enforces policy + role.

    ``must_change_password=True`` is the safe default: an admin creates
    the user with a temporary password and the user is forced to pick
    their own on first login. Pass False only for system-managed
    accounts (e.g. bootstrap super_admin) where the operator already
    knows the credential.

    ``permissions`` (Phase B.3.c.1) is an optional fine-grained
    capability list persisted alongside the user's role. Each entry is
    validated against :data:`app.auth.permissions_catalog.PERMISSIONS`
    at create time; unknown entries raise ``UnknownPermissionError``.
    ``None`` / empty defaults to ``[]`` (deny-by-default).
    """
    if role not in VALID_ROLES:
        raise ValueError(f"role={role!r} is not one of {sorted(VALID_ROLES)}")
    violations = validate_policy(password)
    if violations:
        raise PasswordPolicyError(violations)

    if find_by_username(db, username=username, tenant_id=tenant_id) is not None:
        raise ValueError("username_taken")

    # Phase B.3.c.1 — validate permissions against the catalogue.
    # Import here to avoid a circular import at module load time
    # (permissions_catalog imports nothing from this package).
    from app.auth.permissions_catalog import validate_permissions as _validate_perms

    perms_normalised = _validate_perms(permissions)

    user = User(
        id=str(uuid.uuid4()),
        org_id=tenant_id,
        username=username,
        email=email,
        full_name=full_name,
        hashed_password=hash_password(password),
        role=role,
        active=True,
        must_change_password=must_change_password,
        created_by_user_id=created_by_user_id,
        permissions=perms_normalised,
    )
    db.add(user)

    from app.office.provisioning_service import provision_private_workspace

    provision_private_workspace(
        db,
        user=user,
        source="admin_user_creation",
        actor_user_id=created_by_user_id,
        correlation_ref=f"correlation:admin-user:{(audit_ctx or {}).get('request_id') or user.id}",
    )

    ctx = audit_ctx or {}
    audit.record(
        db,
        kind="user_created",
        org_id=tenant_id,
        user_id=user.id,
        actor_user_id=created_by_user_id,
        payload={
            "username": username,
            "role": role,
            "email_present": bool(email),
            "permissions": perms_normalised,
        },
        ip_address=ctx.get("ip"),
        user_agent=ctx.get("ua"),
        request_id=ctx.get("request_id"),
        commit=False,
    )
    db.commit()
    db.refresh(user)
    return user


def change_password(
    db: Session,
    *,
    user: User,
    new_password: str,
    actor_user_id: str | None = None,
    audit_ctx: dict[str, Any] | None = None,
    revoke_other_sessions: bool = True,
) -> None:
    """Replace ``user.password_hash``. Revokes every session on success.

    The revoke-everywhere behaviour is intentional: if the user changed
    their password because of a suspected compromise, we want the
    attacker logged out immediately.
    """
    violations = validate_policy(new_password)
    if violations:
        raise PasswordPolicyError(violations)

    user.hashed_password = hash_password(new_password)
    user.password_changed_at = datetime.now(UTC)
    user.must_change_password = False
    db.commit()

    if revoke_other_sessions:
        sessions.revoke_all_for_user(db, user_id=user.id, reason="password_changed")

    ctx = audit_ctx or {}
    audit.record(
        db,
        kind="password_changed",
        org_id=user.org_id,
        user_id=user.id,
        actor_user_id=actor_user_id or user.id,
        payload={"sessions_revoked": bool(revoke_other_sessions)},
        ip_address=ctx.get("ip"),
        user_agent=ctx.get("ua"),
        request_id=ctx.get("request_id"),
    )


def deactivate_user(
    db: Session,
    *,
    user: User,
    actor_user_id: str,
    audit_ctx: dict[str, Any] | None = None,
) -> None:
    """Soft-delete + revoke all sessions."""
    user.active = False
    user.deactivated_at = datetime.now(UTC)
    user.deactivated_by_user_id = actor_user_id
    sessions.revoke_all_for_user(db, user_id=user.id, reason="user_deactivated", commit=False)
    ctx = audit_ctx or {}
    audit.record(
        db,
        kind="user_deactivated",
        org_id=user.org_id,
        user_id=user.id,
        actor_user_id=actor_user_id,
        ip_address=ctx.get("ip"),
        user_agent=ctx.get("ua"),
        request_id=ctx.get("request_id"),
        commit=False,
        strict=True,
    )
    db.commit()


def reactivate_user(
    db: Session,
    *,
    user: User,
    actor_user_id: str,
    audit_ctx: dict[str, Any] | None = None,
) -> None:
    """Restore a previously-deactivated user."""
    user.active = True
    user.deactivated_at = None
    user.deactivated_by_user_id = None
    ctx = audit_ctx or {}
    audit.record(
        db,
        kind="user_reactivated",
        org_id=user.org_id,
        user_id=user.id,
        actor_user_id=actor_user_id,
        ip_address=ctx.get("ip"),
        user_agent=ctx.get("ua"),
        request_id=ctx.get("request_id"),
        commit=False,
        strict=True,
    )
    db.commit()


def change_role(
    db: Session,
    *,
    user: User,
    new_role: str,
    actor_user_id: str,
    audit_ctx: dict[str, Any] | None = None,
) -> None:
    """Promote / demote. Validated against ``VALID_ROLES``."""
    if new_role not in VALID_ROLES:
        raise ValueError(f"role={new_role!r} is not one of {sorted(VALID_ROLES)}")
    old_role = user.role
    user.role = new_role
    ctx = audit_ctx or {}
    audit.record(
        db,
        kind="role_changed",
        org_id=user.org_id,
        user_id=user.id,
        actor_user_id=actor_user_id,
        payload={"from": old_role, "to": new_role},
        ip_address=ctx.get("ip"),
        user_agent=ctx.get("ua"),
        request_id=ctx.get("request_id"),
        commit=False,
        strict=True,
    )
    db.commit()


def maybe_rehash(db: Session, user: User, plaintext_password: str) -> None:
    """If the stored hash is below the current bcrypt cost floor, upgrade it.

    Called on a successful login. Transparent to the user; the next
    login is faster (or rather, equally slow but at the configured cost).
    """
    if needs_rehash(user.hashed_password):
        user.hashed_password = hash_password(plaintext_password)
        user.password_changed_at = datetime.now(UTC)
        db.commit()


def update_login_telemetry(
    db: Session,
    *,
    user: User,
    ip_address: str | None,
    user_agent: str | None,
) -> None:
    """Stamp last-login fields after a successful auth."""
    user.last_login_at = datetime.now(UTC)
    if ip_address:
        user.last_login_ip = ip_address[:255]
    if user_agent:
        user.last_login_user_agent = user_agent[:512]
    lockout.register_success(db, user)
    db.commit()
