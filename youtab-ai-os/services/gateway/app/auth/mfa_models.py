"""Phase 5.D — ORM models for MFA + step-up.

Three classes matching ``alembic/versions/0017_mfa_and_password_reset.py``.
``PasswordResetToken`` from :mod:`app.db.user_models` is reused for the
email-driven reset flow (Phase 5.0 already shipped it).
"""
from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    func,
)


class UserMfaTotp(Base):
    """One row per user — encrypted TOTP secret + lifecycle."""

    __tablename__ = "user_mfa_totp"

    id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False, unique=True, index=True)
    org_id = Column(String, nullable=False, index=True)

    encrypted_secret = Column(Text, nullable=False)
    status = Column(
        String, nullable=False, default="pending", server_default="pending"
    )  # 'pending' | 'active' | 'disabled'

    issuer = Column(String(64), nullable=False, default="Youtab", server_default="Youtab")
    account_label = Column(String(320), nullable=False)

    enrolment_started_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    enrolment_confirmed_at = Column(DateTime(timezone=True), nullable=True)
    disabled_at = Column(DateTime(timezone=True), nullable=True)
    last_verified_at = Column(DateTime(timezone=True), nullable=True)

    failure_count = Column(Integer, nullable=False, default=0)
    last_failure_at = Column(DateTime(timezone=True), nullable=True)


class UserRecoveryCode(Base):
    """Single-use, bcrypt-hashed recovery codes (issued in batches of 10)."""

    __tablename__ = "user_recovery_codes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, nullable=False, index=True)
    org_id = Column(String, nullable=False, index=True)

    code_hash = Column(String(128), nullable=False)
    generation_batch_id = Column(String, nullable=False, index=True)

    generated_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    consumed_at = Column(DateTime(timezone=True), nullable=True)
    consumed_ip = Column(String, nullable=True)

    __table_args__ = (
        Index(
            "ix_user_recovery_codes_user_active",
            "user_id", "consumed_at",
        ),
    )


class MfaStepUpGrant(Base):
    """Recent successful MFA confirmation per scope.

    Sensitive endpoints assert that a non-expired grant exists for the
    user and scope. Each successful TOTP / recovery-code verification
    inserts a row with a configurable TTL (default 5 minutes).
    """

    __tablename__ = "mfa_step_up_grants"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, nullable=False, index=True)
    org_id = Column(String, nullable=False, index=True)
    scope = Column(String(64), nullable=False, index=True)
    method = Column(String(16), nullable=False, server_default="totp")

    granted_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    expires_at = Column(DateTime(timezone=True), nullable=False)

    ip_address = Column(String, nullable=True)
    user_agent = Column(String, nullable=True)

    __table_args__ = (
        CheckConstraint("method IN ('totp', 'recovery', 'webauthn')", name="ck_mfa_step_up_method"),
        Index(
            "ix_step_up_user_scope_time",
            "user_id", "scope", "expires_at",
        ),
    )
