"""ORM models for the Phase 5.B self-managed email channel.

Three tables — keep them isolated from ``app/db/email_models.py`` (which
is the legacy Phase 0 ``EmailLog`` / ``OTPCode`` substrate). Phase 5.B
ships its own substrate so we never inherit Phase 0's tenancy gaps.
"""
from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    func,
)

from app.db.database import Base


class EmailVerification(Base):
    """Durable lifecycle of one email-address verification per tenant.

    Lifecycle:
        pending → verified | expired | denied | max_attempts
    """

    __tablename__ = "email_verifications"

    id = Column(String, primary_key=True)
    org_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)
    email = Column(String(320), nullable=False, index=True)
    display_name = Column(String(128), nullable=True)

    verified = Column(Boolean, nullable=False, default=False)
    verification_status = Column(
        String, nullable=False, default="pending", server_default="pending"
    )
    verification_mode = Column(
        String, nullable=False, default="otp", server_default="otp"
    )  # 'otp' | 'magic_link'

    provider = Column(String, nullable=True)
    locale = Column(String(8), nullable=True)
    code_hash = Column(String(128), nullable=True)

    started_at = Column(DateTime(timezone=True), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    attempts = Column(Integer, nullable=False, default=0)
    last_attempt_at = Column(DateTime(timezone=True), nullable=True)

    created_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index("ix_email_verifications_org_email", "org_id", "email", unique=True),
        Index("ix_email_verifications_status", "org_id", "verification_status"),
    )


class EmailMessage(Base):
    """Append-only outbound email log. Joined to bounces by ``message_id``."""

    __tablename__ = "email_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    org_id = Column(String, nullable=False, index=True)
    verification_id = Column(String, nullable=True, index=True)
    message_id = Column(String(255), nullable=False, index=True)
    kind = Column(String, nullable=False)
    from_address = Column(String(320), nullable=False)
    to_address = Column(String(320), nullable=False)
    subject = Column(String(512), nullable=False)
    locale = Column(String(8), nullable=True)
    template = Column(String(64), nullable=True)
    provider = Column(String(64), nullable=False)

    status = Column(
        String, nullable=False, default="queued", server_default="queued"
    )
    error_code = Column(String(64), nullable=True)
    error_message = Column(Text, nullable=True)

    queued_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    sent_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index(
            "ix_email_messages_org_status_time",
            "org_id",
            "status",
            "queued_at",
        ),
    )


class EmailBounce(Base):
    """Bounce + complaint feed. Hard bounces drive auto-suppression."""

    __tablename__ = "email_bounces"

    id = Column(Integer, primary_key=True, autoincrement=True)
    org_id = Column(String, nullable=False, index=True)
    message_id = Column(String(255), nullable=True, index=True)
    email = Column(String(320), nullable=False, index=True)
    kind = Column(String, nullable=False)
    # 'hard_bounce' | 'soft_bounce' | 'complaint' | 'undeliverable'
    hard = Column(Boolean, nullable=False, default=False)
    smtp_code = Column(String(8), nullable=True)
    diagnostic = Column(Text, nullable=True)
    provider = Column(String(64), nullable=False)

    occurred_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index("ix_email_bounces_org_email", "org_id", "email"),
        Index("ix_email_bounces_hard", "email", "hard"),
    )
