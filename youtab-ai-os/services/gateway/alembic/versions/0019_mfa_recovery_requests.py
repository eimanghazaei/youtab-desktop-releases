"""Phase 5.F.1.3 — mfa_recovery_requests table (dual-control state machine).

State machine for super_admin MFA recovery requests:

    pending → approved → executed   (success path)
    pending → approved → email_failed  (post-execute rollback)
    pending → denied
    pending → denied_stale          (target state changed before approval)
    pending → expired               (24h TTL, lazy on read)

Terminal states: executed, email_failed, denied, denied_stale, expired.

Constraints enforced at DB layer (defence in depth alongside app-layer):
* CHECK status enum.
* CHECK approved/executed rows must have approved_by_user_id set AND
  != requested_by_user_id (the two-actor invariant — Phase 5.F.1.3 §5 #1).
* UNIQUE partial index: only one 'pending' row per (org_id, target_user_id).

**SQL safety (Phase 5.F lesson applied):** uses SQLAlchemy
``CheckConstraint`` and ``op.create_index(...postgresql_where=text(...))``
exclusively. NO raw ``op.execute()`` with embedded quotes. Single
quotes inside CheckConstraint expressions are passed verbatim to
PostgreSQL by SQLAlchemy — they do NOT need ``''`` escaping because
they are not interpolated into a larger quoted string.

Revision ID: 0019_mfa_recovery_requests
Revises: 0018_phase_5f_admin_safety_controls
Create Date: 2026-05-14
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text

revision = "0019_mfa_recovery_requests"
down_revision = "0018_phase_5f_admin_safety_controls"
branch_labels = None
depends_on = None


# Status enum values — kept in lockstep with
# app.admin.safety_controls.mfa_recovery.RECOVERY_STATUSES.
# Adding a new value here REQUIRES a paired alembic migration that
# updates the CHECK constraint.
_STATUS_VALUES = (
    "pending",
    "approved",
    "denied",
    "denied_stale",
    "expired",
    "executed",
    "email_failed",
)


def upgrade() -> None:
    op.create_table(
        "mfa_recovery_requests",
        sa.Column("id", sa.String(), primary_key=True),
        # IDs match the existing User.id type (VARCHAR) — see app/db/user_models.py.
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column("target_user_id", sa.String(), nullable=False, index=True),
        sa.Column("requested_by_user_id", sa.String(), nullable=False, index=True),
        sa.Column("approved_by_user_id", sa.String(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="pending"),
        sa.Column("justification", sa.Text(), nullable=False),
        sa.Column("ticket_id", sa.String(length=64), nullable=False),
        sa.Column("deny_reason", sa.Text(), nullable=True),
        sa.Column(
            "requested_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("denied_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("executed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ip_address", sa.String(length=45), nullable=True),
        sa.Column("user_agent", sa.String(length=512), nullable=True),
        sa.Column("request_id_hdr", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
            onupdate=sa.func.now(),
        ),
        # ---- CHECK constraints — Phase 5.F.1.3 §5 + §8 ----
        sa.CheckConstraint(
            "status IN ("
            + ", ".join(f"'{s}'" for s in _STATUS_VALUES)
            + ")",
            name="ck_mfa_recovery_status_enum",
        ),
        # Two-actor invariant: approved/executed rows must have a
        # distinct approver. NULL approved_by is only legal for
        # non-approved-non-executed statuses.
        sa.CheckConstraint(
            "(status NOT IN ('approved', 'executed')) OR "
            "(approved_by_user_id IS NOT NULL AND "
            "approved_by_user_id <> requested_by_user_id)",
            name="ck_mfa_recovery_two_actor",
        ),
    )

    # ---- Indexes ----
    op.create_index(
        "ix_mfa_recovery_status_expires",
        "mfa_recovery_requests",
        ["status", "expires_at"],
    )
    op.create_index(
        "ix_mfa_recovery_requester_time",
        "mfa_recovery_requests",
        ["requested_by_user_id", "requested_at"],
    )
    op.create_index(
        "ix_mfa_recovery_target_status",
        "mfa_recovery_requests",
        ["target_user_id", "status"],
    )

    # UNIQUE partial: only one 'pending' row per (org_id, target_user_id).
    # Postgres-specific; SQLAlchemy passes postgresql_where straight
    # through to the DDL. The single quotes inside text() are NOT
    # interpolated into another quoted string, so no escaping needed.
    op.create_index(
        "uq_mfa_recovery_pending_per_target",
        "mfa_recovery_requests",
        ["org_id", "target_user_id"],
        unique=True,
        postgresql_where=text("status = 'pending'"),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_mfa_recovery_pending_per_target",
        table_name="mfa_recovery_requests",
    )
    op.drop_index(
        "ix_mfa_recovery_target_status",
        table_name="mfa_recovery_requests",
    )
    op.drop_index(
        "ix_mfa_recovery_requester_time",
        table_name="mfa_recovery_requests",
    )
    op.drop_index(
        "ix_mfa_recovery_status_expires",
        table_name="mfa_recovery_requests",
    )
    op.drop_table("mfa_recovery_requests")
