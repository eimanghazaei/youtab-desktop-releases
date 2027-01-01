"""Phase B.3.a — step_up_pending table.

Introduces the substrate for the step-up MFA flow used to gate every
destructive admin action (see ADMIN_PANEL_ROADMAP.md).

**Flow**::

    POST /v1/auth/step-up/request { scope }
      -> Caller is already authenticated (JWT). We take their user_id.
      -> INSERT step_up_pending (user_id, scope, code_hash,
         expires_at = NOW + 5 min, status='pending')
      -> Send 6-digit OTP to the caller's own email address via the
         same SMTP relay used by /auth/register (direct@youtab.nl).
      -> Return { pending_id, expires_at, ttl_seconds }

    POST /v1/auth/step-up/confirm { pending_id, code }
      -> SELECT step_up_pending WHERE id = :pending_id
         AND user_id = <caller>
         AND status = 'pending' AND expires_at > NOW
      -> Verify code_hash == sha256(code); increment attempts on fail.
      -> On success: mint a short-lived (5 min) JWT with claims
         {type='step_up', scope=<scope>, sub=user_id}
      -> UPDATE step_up_pending SET status='used', used_at=NOW
      -> INSERT auth_audit_log (kind='step_up_confirmed')
      -> Return { step_up_token, scope, expires_at }

    <destructive endpoint>  (e.g. POST /v1/admin/users/create)
      -> require_step_up(scope='admin_write') dep reads
         `X-Step-Up-Token` header (or `step_up_token` body field for
         non-header transports), validates JWT type+scope+expiry,
         and matches the caller's own JWT `sub`. Anything else -> 403.

**Scopes.** Free-form string; the service layer defines which values
are legal. Current initial set:
    - ``admin_write``  — add admin, change plan-per-user, force reset
    - ``hard_delete``  — GDPR Art. 17 irreversible user delete
    - ``kill_switch``  — emergency global read-only mode
    - ``pricing``      — change of public pricing / package definitions

**Partial UNIQUE on (user_id, scope)** WHERE status='pending' — only
one active pending step-up per (caller, scope) at a time. If a second
request comes in for the same scope, the service refuses with 429 and
returns the retry hint from the existing row.

OWASP mapping:
* A01 — every destructive endpoint enforces both role AND step-up
        scope. Missing either = 403.
* A02 — OTP stored only as SHA-256 hash; the plaintext code exists
        exclusively inside the delivered email. Step-up JWT is HS256
        signed with the same secret rotation as access tokens.
* A04 — separate table + separate confirm endpoint means the token
        cannot be re-used after status flips to 'used'.
* A07 — 3-attempt cap enforced at service layer (tighter than
        registration's 5, because the caller is already authenticated
        and this is a re-verification). Rate limit: 5 requests /hour
        per user.
* A09 — auth_audit_log entries for step_up_requested,
        step_up_confirmed, step_up_expired, step_up_failed.

**SQL safety:** uses only ``op.create_table`` + ``op.create_index``
+ ``sa.CheckConstraint`` inline. No raw ``op.execute()``.

**Downgrade caveat.** Any pending step-up rows are lost. Deliberate:
step-ups are always short-lived and the flow re-requests from scratch
on the next destructive attempt.

Revision ID: 0038_step_up_pending
Revises: 0037_pending_registrations
Create Date: 2026-07-08
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text


revision = "0038_step_up_pending"
down_revision = "0037_pending_registrations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "step_up_pending",
        sa.Column("id", sa.String(), primary_key=True),
        # FK owner; SQLite portability keeps it as string join rather
        # than a hard FK declaration (matches the 0037 pattern).
        sa.Column("user_id", sa.String(), nullable=False, index=True),
        # Free-form scope tag validated at the service layer.
        sa.Column("scope", sa.String(length=32), nullable=False),
        # 6-digit OTP as SHA-256 hash. Plaintext code NEVER persisted;
        # only sent to the caller's own email inbox.
        sa.Column("code_hash", sa.String(length=128), nullable=False),
        sa.Column(
            "code_generated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "attempts",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        # Terminal status. 'pending' = active waiting for OTP;
        # 'used' = confirmed, step-up JWT was minted; 'expired' = TTL
        # passed OR attempts exhausted; 'abandoned' = superseded by
        # a later request or admin-cancelled.
        sa.Column(
            "status",
            sa.String(length=16),
            nullable=False,
            server_default="pending",
        ),
        sa.Column(
            "used_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        # SHA-256 of client IP + UA for audit correlation without
        # persisting raw PII (A09 defense in depth).
        sa.Column("ip_hash", sa.String(length=64), nullable=True),
        sa.Column("user_agent_hash", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        # ---- CHECK constraints ------------------------------------
        sa.CheckConstraint(
            "status IN ('pending', 'used', 'expired', 'abandoned')",
            name="ck_step_up_pending_status_enum",
        ),
        sa.CheckConstraint(
            "attempts >= 0",
            name="ck_step_up_pending_attempts_nonneg",
        ),
        # Used rows must have used_at timestamp for audit correlation.
        sa.CheckConstraint(
            "(status != 'used') OR (used_at IS NOT NULL)",
            name="ck_step_up_pending_used_audited",
        ),
    )

    # ---- Indexes ----------------------------------------------------
    # Hot path: TTL sweep + cleanup jobs scan by (status, expires_at).
    op.create_index(
        "ix_step_up_pending_status_expires",
        "step_up_pending",
        ["status", "expires_at"],
    )
    # Rate-limit lookup: "how many step-up requests from this user in
    # the last hour?" driven by (user_id, created_at).
    op.create_index(
        "ix_step_up_pending_user_time",
        "step_up_pending",
        ["user_id", "created_at"],
    )
    # Rate-limit correlation on the network side (per-IP window).
    op.create_index(
        "ix_step_up_pending_ip_time",
        "step_up_pending",
        ["ip_hash", "created_at"],
    )
    # Partial UNIQUE on (user_id, scope) — only one ACTIVE pending
    # step-up per (caller, scope) at a time. Used/expired/abandoned
    # rows can coexist for audit history. Both dialect-specific WHERE
    # companions (0034/0035/0037 portability pattern).
    op.create_index(
        "uq_step_up_pending_active",
        "step_up_pending",
        ["user_id", "scope"],
        unique=True,
        postgresql_where=text("status = 'pending'"),
        sqlite_where=text("status = 'pending'"),
    )


def downgrade() -> None:
    # Defensive: index drops are wrapped in ``IF EXISTS`` so a partial
    # apply-then-rollback still yields a clean rollback path. The
    # partial UNIQUE index in particular can be reported by PostgreSQL
    # under a slightly different internal name when the ``unique=True``
    # + ``postgresql_where`` combination is used, and the sandbox
    # dry-run job exercised that edge case (2026-07-08).
    op.execute("DROP INDEX IF EXISTS uq_step_up_pending_active")
    op.execute("DROP INDEX IF EXISTS ix_step_up_pending_ip_time")
    op.execute("DROP INDEX IF EXISTS ix_step_up_pending_user_time")
    op.execute("DROP INDEX IF EXISTS ix_step_up_pending_status_expires")
    op.execute("DROP TABLE IF EXISTS step_up_pending")
