"""Phase 5.F.1.3 — ORM for ``mfa_recovery_requests`` (dual-control queue).

State machine (see migration 0019 + design doc §5):

    pending → approved → executed | email_failed
    pending → denied
    pending → denied_stale
    pending → expired

Terminal states: executed, email_failed, denied, denied_stale, expired.

Constraints enforced at DB layer (CheckConstraint + UNIQUE partial):
* status is in the documented enum.
* approved/executed rows MUST have a distinct approver (two-actor invariant).
* Only one ``pending`` row per ``(org_id, target_user_id)`` tuple.
"""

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
    Text,
    UniqueConstraint,
    func,
)

# Status enum mirrored from migration 0019. Update both in lockstep.
RECOVERY_STATUS_PENDING: str = "pending"
RECOVERY_STATUS_APPROVED: str = "approved"
RECOVERY_STATUS_DENIED: str = "denied"
RECOVERY_STATUS_DENIED_STALE: str = "denied_stale"
RECOVERY_STATUS_EXPIRED: str = "expired"
RECOVERY_STATUS_EXECUTED: str = "executed"
RECOVERY_STATUS_EMAIL_FAILED: str = "email_failed"

RECOVERY_STATUSES: frozenset[str] = frozenset(
    {
        RECOVERY_STATUS_PENDING,
        RECOVERY_STATUS_APPROVED,
        RECOVERY_STATUS_DENIED,
        RECOVERY_STATUS_DENIED_STALE,
        RECOVERY_STATUS_EXPIRED,
        RECOVERY_STATUS_EXECUTED,
        RECOVERY_STATUS_EMAIL_FAILED,
    }
)

# States from which no further transition is allowed (audit-trail
# integrity invariant — see Phase 5.F.1.3 §5 #3).
RECOVERY_TERMINAL_STATUSES: frozenset[str] = frozenset(
    {
        RECOVERY_STATUS_DENIED,
        RECOVERY_STATUS_DENIED_STALE,
        RECOVERY_STATUS_EXPIRED,
        RECOVERY_STATUS_EXECUTED,
        RECOVERY_STATUS_EMAIL_FAILED,
    }
)


class MfaRecoveryRequest(Base):
    """A super_admin's request to recover a user's MFA, pending approval
    by a SECOND super_admin (Phase 5.F.1.3 dual-control)."""

    __tablename__ = "mfa_recovery_requests"
    __table_args__ = (
        UniqueConstraint(
            "id",
            "org_id",
            "target_user_id",
            name="uq_mfa_recovery_request_tenant_target",
        ),
    )

    id = Column(String, primary_key=True)
    org_id = Column(String, nullable=False, index=True)
    target_user_id = Column(String, nullable=False, index=True)
    requested_by_user_id = Column(String, nullable=False, index=True)
    approved_by_user_id = Column(String, nullable=True)

    status = Column(
        String(32),
        nullable=False,
        default=RECOVERY_STATUS_PENDING,
        server_default=RECOVERY_STATUS_PENDING,
    )

    justification = Column(Text, nullable=False)
    ticket_id = Column(String(64), nullable=False)
    deny_reason = Column(Text, nullable=True)

    requested_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    expires_at = Column(DateTime(timezone=True), nullable=False)
    approved_at = Column(DateTime(timezone=True), nullable=True)
    denied_at = Column(DateTime(timezone=True), nullable=True)
    executed_at = Column(DateTime(timezone=True), nullable=True)

    ip_address = Column(String(45), nullable=True)
    user_agent = Column(String(512), nullable=True)
    request_id_hdr = Column(String(64), nullable=True)

    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


MFA_NOTIFICATION_PENDING = "pending"
MFA_NOTIFICATION_SENDING = "sending"
MFA_NOTIFICATION_SENT = "sent"
MFA_NOTIFICATION_FAILED = "failed"
MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN = "accepted_commit_unknown"
MFA_NOTIFICATION_STATUSES = frozenset(
    {
        MFA_NOTIFICATION_PENDING,
        MFA_NOTIFICATION_SENDING,
        MFA_NOTIFICATION_SENT,
        MFA_NOTIFICATION_FAILED,
        MFA_NOTIFICATION_ACCEPTED_COMMIT_UNKNOWN,
    }
)


class MfaRecoveryNotificationOutbox(Base):
    """Durable, idempotent notification intent for an authoritative reset.

    The reset and this row commit together.  ``sending`` is persisted before
    SMTP handoff, so a process/DB failure after handoff is never interpreted as
    permission to send the same security notification again.
    """

    __tablename__ = "mfa_recovery_notification_outbox"
    __table_args__ = (
        Index(
            "ix_mfa_recovery_notification_tenant_status",
            "org_id",
            "target_user_id",
            "status",
        ),
        CheckConstraint(
            "status IN ('pending','sending','sent','failed','accepted_commit_unknown')",
            name="ck_mfa_recovery_notification_status",
        ),
        CheckConstraint(
            "attempt_count >= 0",
            name="ck_mfa_recovery_notification_attempt_count",
        ),
        CheckConstraint(
            "status <> 'sent' OR (provider_message_id IS NOT NULL "
            "AND accepted_at IS NOT NULL AND sent_at IS NOT NULL)",
            name="ck_mfa_recovery_notification_sent_evidence",
        ),
        CheckConstraint(
            "(provider_message_id IS NULL) = (accepted_at IS NULL)",
            name="ck_mfa_recovery_notification_acceptance_pair",
        ),
        CheckConstraint(
            "provider_message_id IS NULL OR " "status IN ('accepted_commit_unknown','sent')",
            name="ck_mfa_recovery_notification_acceptance_state",
        ),
        CheckConstraint(
            "sent_at IS NULL OR status = 'sent'",
            name="ck_mfa_recovery_notification_sent_state",
        ),
        CheckConstraint(
            "(status = 'pending' AND attempt_count = 0) OR "
            "(status <> 'pending' AND attempt_count >= 1)",
            name="ck_mfa_recovery_notification_attempt_state",
        ),
        ForeignKeyConstraint(
            ["recovery_request_id", "org_id", "target_user_id"],
            [
                "mfa_recovery_requests.id",
                "mfa_recovery_requests.org_id",
                "mfa_recovery_requests.target_user_id",
            ],
            name="fk_mfa_recovery_notification_exact_request",
            ondelete="RESTRICT",
        ),
    )

    id = Column(String, primary_key=True)
    recovery_request_id = Column(
        String,
        nullable=True,
        unique=True,
    )
    org_id = Column(String, nullable=False)
    target_user_id = Column(String, nullable=False)
    idempotency_key = Column(String(160), nullable=False, unique=True)
    recipient = Column(String(320), nullable=False)
    subject = Column(String(255), nullable=False)
    text_body = Column(Text, nullable=False)
    message_id = Column(String(255), nullable=False, unique=True)
    status = Column(
        String(32),
        nullable=False,
        default=MFA_NOTIFICATION_PENDING,
        server_default=MFA_NOTIFICATION_PENDING,
    )
    attempt_count = Column(Integer, nullable=False, default=0, server_default="0")
    provider_message_id = Column(String(255), nullable=True)
    last_error = Column(Text, nullable=True)
    accepted_at = Column(DateTime(timezone=True), nullable=True)
    sent_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
