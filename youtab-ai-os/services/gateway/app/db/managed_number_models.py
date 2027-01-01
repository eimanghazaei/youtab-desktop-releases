"""Persistence for the Youtab-managed phone number pool.

Users / orgs that don't want to bring their own verified number can
subscribe to a managed-numbers plan and place outbound calls from
Youtab-provisioned numbers. The schema is deliberately separate from
``verified_phone_numbers`` and ``company_phone_numbers`` because the
ownership model is different — the user *rents* the number from us;
we own it; subscription cancellation releases it back to the pool.

Plan codes are documented in ``app/voice/managed_numbers.py``.
"""
from __future__ import annotations

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Index,
    JSON,
    String,
    func,
)

from app.db.database import Base


class ManagedPhoneNumber(Base):
    """A pool of Youtab-owned numbers awaiting (or under) assignment."""

    __tablename__ = "managed_phone_numbers"

    id = Column(String, primary_key=True)
    phone_number = Column(String, nullable=False, unique=True, index=True)
    country_code = Column(String, nullable=False, index=True)
    capabilities = Column(JSON, nullable=False, default=list)   # ["voice", "sms"]
    pool = Column(String, nullable=False, default="default")    # tier separation if needed
    provider = Column(String, nullable=False, default="twilio")
    external_number_id = Column(String, nullable=True)          # Twilio PN SID
    status = Column(String, nullable=False, default="available", index=True)
    # 'available' | 'assigned' | 'retired' | 'quarantined'
    created_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index("ix_managed_phone_numbers_status_pool", "status", "pool"),
    )


class ManagedNumberAssignment(Base):
    """A live or historical assignment of a managed number to a tenant.

    Only one ``released_at IS NULL`` row may exist per number at a time
    (enforced via the unique partial index in the migration). Releases
    are recorded with ``released_at`` set; the row stays in the table
    for historical billing + audit.
    """

    __tablename__ = "managed_number_assignments"

    id = Column(String, primary_key=True)
    managed_number_id = Column(
        String,
        ForeignKey("managed_phone_numbers.id"),
        nullable=False,
        index=True,
    )
    tenant_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)
    plan_code = Column(String, nullable=False)
    display_name = Column(String, nullable=True)
    assigned_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    released_at = Column(DateTime(timezone=True), nullable=True)
    release_reason = Column(String, nullable=True)
