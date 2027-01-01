"""Versioned records for Owner-managed control-plane domains."""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import JSON, Column, DateTime, Index, Integer, String, UniqueConstraint
from sqlalchemy.sql import func


class SuperadminControlRecord(Base):
    __tablename__ = "superadmin_control_records"

    id = Column(String(64), primary_key=True)
    domain = Column(String(48), nullable=False, index=True)
    name = Column(String(128), nullable=False)
    kind = Column(String(48), nullable=False)
    status = Column(String(32), nullable=False, index=True)
    version = Column(Integer, nullable=False, default=1)
    config = Column(JSON, nullable=False, default=dict)
    created_by = Column(String(64), nullable=False)
    updated_by = Column(String(64), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        UniqueConstraint("domain", "name", name="uq_superadmin_control_domain_name"),
        Index("ix_superadmin_control_domain_status", "domain", "status"),
    )


__all__ = ["SuperadminControlRecord"]
