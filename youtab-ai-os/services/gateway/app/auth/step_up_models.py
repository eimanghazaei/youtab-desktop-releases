"""Phase B.3.a — SQLAlchemy ORM for the step_up_pending table.

Mirrors the alembic migration ``0038_step_up_pending``. Kept as its
own module (not folded into ``mfa_models.py``) because step-up is a
distinct concern: it gates *destructive* actions post-login, whereas
the classic MFA models gate *login itself*.

Status semantics:

* ``pending``   — active waiting for OTP; the (user_id, scope) pair
                  cannot have another concurrent pending row.
* ``used``      — code was confirmed; a step-up JWT was minted. The
                  ``used_at`` timestamp is required (CHECK).
* ``expired``   — TTL passed OR attempts exhausted; the confirm
                  endpoint refuses this row.
* ``abandoned`` — a later request superseded this one, or an admin
                  cancelled it via a future admin route.

Scope enum lives here as a Python set because we don't want to lock
callers into a specific list at the DB layer — new scopes should be
addable without another migration.
"""

from __future__ import annotations

from app.db.models import Base
from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Index,
    Integer,
    String,
)
from sqlalchemy.sql import func

# ---------------------------------------------------------------------------
# Status constants
# ---------------------------------------------------------------------------


STATUS_PENDING = "pending"
STATUS_USED = "used"
STATUS_EXPIRED = "expired"
STATUS_ABANDONED = "abandoned"

STATUS_ALL = (STATUS_PENDING, STATUS_USED, STATUS_EXPIRED, STATUS_ABANDONED)


# ---------------------------------------------------------------------------
# Scope catalogue
# ---------------------------------------------------------------------------


# Every destructive route must declare one of these when it wires
# ``require_step_up(scope)``. Adding a new scope: append it here and
# use it in the route decorator; no DB migration needed.
SCOPE_ADMIN_WRITE = "admin_write"  # add admin, force reset, plan change
SCOPE_PRICING = "pricing"  # change public pricing / packages
SCOPE_HARD_DELETE = "hard_delete"  # GDPR Art. 17 irreversible delete
SCOPE_KILL_SWITCH = "kill_switch"  # emergency global read-only mode
SCOPE_COGNITIVE_FLAG_CHANGE = "cognitive_flag_change"  # flip a per-tenant cognitive feature flag
SCOPE_LEARNING_ADOPTION = "learning_adoption"  # adopt, roll back, or revoke learned artifacts
SCOPE_LEARNING_VERIFICATION = "learning_verification"  # governed candidate/evidence evaluation
SCOPE_BUSINESS_READ_POLICY = "business_read_policy"  # versioned Office read admission
SCOPE_CREDIT_GRANT = "credit_grant"  # Owner-funded customer credit

VALID_SCOPES = frozenset(
    {
        SCOPE_ADMIN_WRITE,
        SCOPE_PRICING,
        SCOPE_HARD_DELETE,
        SCOPE_KILL_SWITCH,
        SCOPE_COGNITIVE_FLAG_CHANGE,
        SCOPE_LEARNING_ADOPTION,
        SCOPE_LEARNING_VERIFICATION,
        SCOPE_BUSINESS_READ_POLICY,
        SCOPE_CREDIT_GRANT,
    }
)

# The scopes whose ``request_step_up`` requires a fresh password
# re-entry in addition to the OTP. Owner-approved policy (hybrid
# model, ADMIN_PANEL_ROADMAP.md §PR 3a).
SCOPES_REQUIRING_PASSWORD = frozenset(
    {
        SCOPE_HARD_DELETE,
        SCOPE_KILL_SWITCH,
        SCOPE_CREDIT_GRANT,
    }
)


# ---------------------------------------------------------------------------
# ORM model
# ---------------------------------------------------------------------------


class StepUpPending(Base):
    """One row per step-up OTP that has been issued.

    Written by :func:`app.auth.step_up_service.request_step_up`; read +
    updated by :func:`app.auth.step_up_service.confirm_step_up`. The
    swept-away portion is handled by an async cleanup job (Phase 3d).
    """

    __tablename__ = "step_up_pending"

    id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False, index=True)
    scope = Column(String(32), nullable=False)
    code_hash = Column(String(128), nullable=False)
    code_generated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    expires_at = Column(DateTime(timezone=True), nullable=False)
    attempts = Column(Integer, nullable=False, default=0, server_default="0")
    status = Column(
        String(16),
        nullable=False,
        default=STATUS_PENDING,
        server_default=STATUS_PENDING,
    )
    used_at = Column(DateTime(timezone=True), nullable=True)
    ip_hash = Column(String(64), nullable=True)
    user_agent_hash = Column(String(64), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'used', 'expired', 'abandoned')",
            name="ck_step_up_pending_status_enum",
        ),
        CheckConstraint(
            "attempts >= 0",
            name="ck_step_up_pending_attempts_nonneg",
        ),
        CheckConstraint(
            "(status != 'used') OR (used_at IS NOT NULL)",
            name="ck_step_up_pending_used_audited",
        ),
        Index(
            "ix_step_up_pending_status_expires",
            "status",
            "expires_at",
        ),
        Index(
            "ix_step_up_pending_user_time",
            "user_id",
            "created_at",
        ),
        Index(
            "ix_step_up_pending_ip_time",
            "ip_hash",
            "created_at",
        ),
        # Partial UNIQUE on (user_id, scope) WHERE status='pending' is
        # declared inside the migration (``0038_step_up_pending.py``)
        # because the sqlite_where + postgresql_where pair only lives
        # in the ``op.create_index`` call, not in a declarative Index
        # keyword. That is the same 0037 pattern.
    )


__all__ = [
    "SCOPES_REQUIRING_PASSWORD",
    "SCOPE_ADMIN_WRITE",
    "SCOPE_BUSINESS_READ_POLICY",
    "SCOPE_COGNITIVE_FLAG_CHANGE",
    "SCOPE_CREDIT_GRANT",
    "SCOPE_HARD_DELETE",
    "SCOPE_KILL_SWITCH",
    "SCOPE_LEARNING_ADOPTION",
    "SCOPE_LEARNING_VERIFICATION",
    "SCOPE_PRICING",
    "STATUS_ABANDONED",
    "STATUS_ALL",
    "STATUS_EXPIRED",
    "STATUS_PENDING",
    "STATUS_USED",
    "VALID_SCOPES",
    "StepUpPending",
]
