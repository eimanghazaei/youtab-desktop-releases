"""Phase B.2 — ORM for ``pending_registrations``.

Companion to migration ``0037_pending_registrations``. Registered
with ``Base.metadata`` so ``create_all`` produces the table when the
CI migration-dry-run job bootstraps schema before stamp+downgrade
round-trip.

Status enum mirrors migration ``_STATUS_VALUES`` at module top;
update both in lockstep with a paired alembic migration (0033/0034
pattern).

See ``alembic/versions/0037_pending_registrations.py`` for full
schema, CHECK constraint semantics, lifecycle notes, and OWASP
mapping. This module contains only the ORM shape needed for
``Base.metadata.create_all`` fidelity + service-layer typing.
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Index,
    Integer,
    String,
    func,
    text,
)

# Status enum mirror of migration.
STATUS_PENDING: str = "pending"
STATUS_VERIFIED: str = "verified"
STATUS_EXPIRED: str = "expired"
STATUS_ABANDONED: str = "abandoned"

STATUS_VALUES: frozenset[str] = frozenset(
    {STATUS_PENDING, STATUS_VERIFIED, STATUS_EXPIRED, STATUS_ABANDONED}
)

# Terminal states — no transition out is allowed by the service layer.
TERMINAL_STATUSES: frozenset[str] = frozenset({STATUS_VERIFIED, STATUS_EXPIRED, STATUS_ABANDONED})


# OTP + attempt caps — mirrored at service layer + env-tunable.
DEFAULT_OTP_TTL_MINUTES: int = 5
DEFAULT_MAX_ATTEMPTS: int = 5


class PendingRegistration(Base):
    """A pre-signup pending row awaiting OTP verification.

    Lifecycle: pending -> verified (users row created + this row
    marked verified for audit) OR pending -> expired (TTL passed or
    attempts exhausted) OR pending -> abandoned (admin cancellation).

    Partial UNIQUE on ``email`` WHERE status='pending' ensures only
    one active pending signup per email at a time (email-lockout
    attack defence).
    """

    __tablename__ = "pending_registrations"

    id = Column(String, primary_key=True)
    org_id = Column(String, nullable=False, index=True)

    email = Column(String(320), nullable=False)
    password_hash = Column(String(128), nullable=False)

    first_name = Column(String(128), nullable=False)
    last_name = Column(String(128), nullable=False)
    birth_date = Column(Date, nullable=False)
    company_name = Column(String(256), nullable=True)

    code_hash = Column(String(128), nullable=False)
    code_generated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    expires_at = Column(DateTime(timezone=True), nullable=False)
    attempts = Column(Integer, nullable=False, default=0, server_default=text("0"))

    status = Column(
        String(16),
        nullable=False,
        default=STATUS_PENDING,
        server_default=STATUS_PENDING,
    )
    verified_at = Column(DateTime(timezone=True), nullable=True)

    ip_hash = Column(String(64), nullable=True)
    user_agent_hash = Column(String(64), nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'verified', 'expired', 'abandoned')",
            name="ck_pending_registrations_status_enum",
        ),
        CheckConstraint(
            "attempts >= 0",
            name="ck_pending_registrations_attempts_nonneg",
        ),
        CheckConstraint(
            "(status != 'verified') OR (verified_at IS NOT NULL)",
            name="ck_pending_registrations_verified_audited",
        ),
        Index(
            "ix_pending_registrations_status_expires",
            "status",
            "expires_at",
        ),
        Index(
            "ix_pending_registrations_ip_time",
            "ip_hash",
            "created_at",
        ),
        Index(
            "ix_pending_registrations_org_status",
            "org_id",
            "status",
        ),
        # Partial UNIQUE — one active pending row per email. Both
        # dialect-specific WHERE companions (Phase F #19).
        Index(
            "uq_pending_registrations_active_email",
            "email",
            unique=True,
            postgresql_where=text("status = 'pending'"),
            sqlite_where=text("status = 'pending'"),
        ),
    )
