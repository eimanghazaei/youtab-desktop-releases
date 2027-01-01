"""Phase 5.F.1.4.b — ORM for ``super_admin_ip_allowlist``.

Per-super_admin IP allow-list with CIDR support. See migration
``0020_super_admin_ip_allowlist`` for the schema + CHECK constraints.

Status enum values are mirrored from the migration; update both in
lockstep with a paired alembic migration.
"""
from __future__ import annotations

from sqlalchemy import Boolean, Column, DateTime, String, Text, false, func

from app.db.database import Base


STATUS_ACTIVE: str = "active"
STATUS_DISABLED: str = "disabled"
STATUS_EXPIRED: str = "expired"

STATUS_VALUES: frozenset[str] = frozenset(
    {STATUS_ACTIVE, STATUS_DISABLED, STATUS_EXPIRED}
)

# Terminal states — no transition out is allowed by the service layer.
TERMINAL_STATUSES: frozenset[str] = frozenset(
    {STATUS_DISABLED, STATUS_EXPIRED}
)


FAMILY_IPV4: str = "ipv4"
FAMILY_IPV6: str = "ipv6"

FAMILY_VALUES: frozenset[str] = frozenset({FAMILY_IPV4, FAMILY_IPV6})


class SuperAdminIpAllowlist(Base):
    """A super_admin's IP allow-list entry. Multiple per super_admin
    (one per CIDR / label). Soft-delete via ``status=disabled`` to
    preserve audit trail."""

    __tablename__ = "super_admin_ip_allowlist"

    id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False, index=True)
    cidr = Column(String(64), nullable=False)
    cidr_family = Column(String(8), nullable=False)
    label = Column(String(128), nullable=False)
    status = Column(
        String(16),
        nullable=False,
        default=STATUS_ACTIVE,
        server_default=STATUS_ACTIVE,
    )

    created_by_user_id = Column(String, nullable=False)
    created_at = Column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    expires_at = Column(DateTime(timezone=True), nullable=True)
    last_used_at = Column(DateTime(timezone=True), nullable=True)

    # §5 #9 last-entry sweep protection flag.
    expires_at_overdue = Column(
        Boolean, nullable=False, default=False, server_default=false()
    )

    disabled_at = Column(DateTime(timezone=True), nullable=True)
    disabled_by_user_id = Column(String, nullable=True)
    disabled_reason = Column(Text, nullable=True)
    notes = Column(Text, nullable=True)

    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
