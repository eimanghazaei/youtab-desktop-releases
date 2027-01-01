"""Durable, independently revocable personal Voice Memory grants."""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
    text,
)

VOICE_MEMORY_CAPABILITY = "long_term_memory"


class VoiceMemoryGrantLedger(Base):
    """Retained authority history; revocation closes a row instead of deleting it."""

    __tablename__ = "voice_memory_grants"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=False, index=True)
    capability = Column(String(32), nullable=False, default=VOICE_MEMORY_CAPABILITY)
    grant_epoch = Column(Integer, nullable=False)
    issued_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    expires_at = Column(DateTime(timezone=True), nullable=True)
    issued_by_user_id = Column(String, nullable=False)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    revoked_by_user_id = Column(String, nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["user_id", "tenant_id"],
            ["users.id", "users.org_id"],
            name="fk_voice_memory_grant_principal",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "capability = 'long_term_memory'",
            name="ck_voice_memory_grant_capability",
        ),
        CheckConstraint("grant_epoch >= 1", name="ck_voice_memory_grant_epoch"),
        CheckConstraint(
            "issued_by_user_id = user_id",
            name="ck_voice_memory_grant_self_issued",
        ),
        CheckConstraint(
            "expires_at IS NULL OR expires_at > issued_at",
            name="ck_voice_memory_grant_expiry",
        ),
        CheckConstraint(
            "(revoked_at IS NULL AND revoked_by_user_id IS NULL) OR "
            "(revoked_at IS NOT NULL AND revoked_by_user_id = user_id)",
            name="ck_voice_memory_grant_revocation_shape",
        ),
        UniqueConstraint(
            "tenant_id",
            "user_id",
            "capability",
            "grant_epoch",
            name="uq_voice_memory_grant_epoch",
        ),
        Index(
            "uq_voice_memory_grant_active",
            "tenant_id",
            "user_id",
            "capability",
            unique=True,
            postgresql_where=text("revoked_at IS NULL"),
            sqlite_where=text("revoked_at IS NULL"),
        ),
        Index(
            "ix_voice_memory_grant_principal_epoch",
            "tenant_id",
            "user_id",
            "capability",
            "grant_epoch",
        ),
    )


__all__ = ["VOICE_MEMORY_CAPABILITY", "VoiceMemoryGrantLedger"]
