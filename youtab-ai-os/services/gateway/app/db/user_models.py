"""User identity + production auth tables (Phase 5.0).

The base ``User`` row predates Phase 5.0 — referenced by the ``orgs`` and
``admin`` services. Existing columns kept exactly as-is. Phase 5.0 adds
production auth columns (password lifecycle, lockout, email verification,
last-login telemetry, MFA flag, soft-delete metadata) plus three new
tables: ``user_sessions``, ``auth_audit_log``, ``password_reset_tokens``.

Secrets (refresh tokens, reset tokens) are stored as hashes only.
Lifecycle is soft-delete + audit-preserving.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)

# Role catalogue (plain strings for portability).
ROLE_SUPER_ADMIN = "super_admin"
ROLE_TENANT_ADMIN = "tenant_admin"
ROLE_OPERATOR = "operator"
# Phase B.3.c-support-role — support sits between operator and viewer.
# Operator is technical ops (unlock, revoke sessions, migration runs);
# support is customer-facing (view accounts, verify emails, help
# tickets). Split kept explicit so a compromised support account
# cannot reach an ops-only endpoint by role check alone.
ROLE_SUPPORT = "support"
ROLE_VIEWER = "viewer"
VALID_ROLES = frozenset(
    {
        ROLE_SUPER_ADMIN,
        ROLE_TENANT_ADMIN,
        ROLE_OPERATOR,
        ROLE_SUPPORT,
        ROLE_VIEWER,
    }
)

# super_admin lives in this synthetic tenant so the UNIQUE (org_id, username)
# index always has a non-null tenant value.
PLATFORM_TENANT_ID = "_platform"


class User(Base):
    """Identity record. Legacy columns preserved exactly; Phase 5.0 fields
    are additive and defaulted so existing callers keep working unchanged.
    """

    __tablename__ = "users"

    # Legacy / required identity.
    id = Column(String, primary_key=True, index=True)
    org_id = Column(String, nullable=False, index=True)
    username = Column(String, nullable=False)
    hashed_password = Column(String, nullable=False)
    role = Column(String, default=ROLE_VIEWER, nullable=False)
    # Phase B.3.c.1 — fine-grained capabilities on top of the coarse role.
    # See ``app.auth.permissions_catalog.PERMISSIONS``. super_admin ignores
    # this column (the require_permission dep short-circuits for owners).
    permissions = Column(JSON, nullable=False, default=list, server_default="[]")
    active = Column(Boolean, default=True, nullable=False)

    # Phase 5.0: contact + profile.
    email = Column(String, nullable=True)
    full_name = Column(String, nullable=True)

    # B3: explicit language preference (BCP 47), rule 1 of the resolver in
    # app.i18n.resolver. NULL means "never chose" — a distinct fact from
    # choosing English — so the resolver falls through and the user keeps being
    # mirrored. Only a deliberate user action may write this; a single Persian
    # message must never repaint the profile.
    language = Column(String(length=16), nullable=True)

    # Phase 5.0: credentials lifecycle.
    password_changed_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    must_change_password = Column(Boolean, default=False, nullable=False)

    # Phase 5.0: email verification.
    email_verified = Column(Boolean, default=True, nullable=False)
    email_verified_at = Column(DateTime(timezone=True), nullable=True)

    # Phase 5.0: lockout (OWASP A07 — anti-brute-force).
    locked = Column(Boolean, default=False, nullable=False)
    locked_at = Column(DateTime(timezone=True), nullable=True)
    locked_reason = Column(String, nullable=True)
    failed_login_count = Column(Integer, default=0, nullable=False)
    last_failed_login_at = Column(DateTime(timezone=True), nullable=True)

    # Phase 5.0: last-login telemetry.
    last_login_at = Column(DateTime(timezone=True), nullable=True)
    last_login_ip = Column(String, nullable=True)
    last_login_user_agent = Column(String, nullable=True)

    # Phase 5.0: MFA flag. TOTP enrolment in 5.0.1.
    mfa_enabled = Column(Boolean, default=False, nullable=False)
    mfa_secret_encrypted = Column(Text, nullable=True)
    mfa_enrolled_at = Column(DateTime(timezone=True), nullable=True)

    # Phase 5.F.1.4.c: per-user WebAuthn policy mode.
    # DB column + CHECK created in migration 0021. Three values:
    # 'webauthn_required' / 'webauthn_preferred' / 'webauthn_optional'.
    # Default 'webauthn_optional' so existing super_admins are not
    # locked out on rollout day. The two-credential-minimum invariant
    # for flipping to 'webauthn_required' lives in the admin PATCH
    # endpoint (Phase 5.F.1.4.c Commit 3b), not here.
    webauthn_policy = Column(
        String(32),
        default="webauthn_optional",
        server_default="webauthn_optional",
        nullable=False,
    )

    # Phase 5.0: soft-delete + audit metadata.
    deactivated_at = Column(DateTime(timezone=True), nullable=True)
    deactivated_by_user_id = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    created_by_user_id = Column(String, nullable=True)

    # Phase B.2: public-signup profile fields captured on the register form.
    # All nullable so legacy rows (admin-created users, no signup form)
    # remain valid without backfill. Public signups populate all three.
    # Birth date stored as DATE (form submits DD/MM/YYYY, server parses).
    first_name = Column(String(128), nullable=True)
    last_name = Column(String(128), nullable=True)
    birth_date = Column(Date, nullable=True)

    __table_args__ = (
        UniqueConstraint("id", "org_id", name="uq_users_id_org_id"),
        Index("ix_users_org_username", "org_id", "username", unique=True),
        Index("ix_users_org_email", "org_id", "email"),
        Index("ix_users_active", "active"),
        Index("ix_users_role", "role"),
    )

    @property
    def tenant_id(self) -> str:
        """Semantic alias for ``org_id``. New code should prefer this."""
        return self.org_id  # type: ignore[return-value]

    @property
    def password_hash(self) -> str:
        """Semantic alias for ``hashed_password``."""
        return self.hashed_password  # type: ignore[return-value]


class UserSession(Base):
    """Refresh-token grant. SHA-256 hash storage, revocable, audit-friendly."""

    __tablename__ = "user_sessions"

    id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    org_id = Column(String, nullable=False, index=True)
    refresh_token_hash = Column(String, nullable=False, unique=True, index=True)

    issued_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    last_used_at = Column(DateTime(timezone=True), nullable=True)

    device_label = Column(String, nullable=True)
    ip_address = Column(String, nullable=True)
    user_agent = Column(String, nullable=True)

    revoked = Column(Boolean, default=False, nullable=False, index=True)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    revoked_reason = Column(String, nullable=True)

    __table_args__ = (Index("ix_user_sessions_user_active", "user_id", "revoked"),)


class AuthAuditLog(Base):
    """Append-only audit log of every auth event.

    Kinds: login_success, login_failure, account_locked, account_unlocked,
    password_changed, password_reset_requested, password_reset_completed,
    refresh_success, refresh_failure, logout, all_sessions_revoked,
    user_created, user_updated, user_deactivated, user_reactivated,
    role_changed, mfa_enabled, mfa_disabled, email_verified.
    """

    __tablename__ = "auth_audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    org_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)
    kind = Column(String, nullable=False, index=True)
    payload = Column(Text, nullable=True)
    ip_address = Column(String, nullable=True)
    user_agent = Column(String, nullable=True)
    request_id = Column(String, nullable=True)
    actor_user_id = Column(String, nullable=True)
    occurred_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    __table_args__ = (
        Index("ix_auth_audit_org_kind_time", "org_id", "kind", "occurred_at"),
        Index("ix_auth_audit_user_time", "user_id", "occurred_at"),
    )


class PasswordResetToken(Base):
    """One-time, bcrypt-hashed, single-use reset token."""

    __tablename__ = "password_reset_tokens"

    id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    org_id = Column(String, nullable=False, index=True)
    token_hash = Column(String, nullable=False, unique=True, index=True)

    issued_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    consumed_at = Column(DateTime(timezone=True), nullable=True)

    requested_ip = Column(String, nullable=True)
    requested_user_agent = Column(String, nullable=True)

    __table_args__ = (Index("ix_password_reset_user_active", "user_id", "consumed_at"),)
