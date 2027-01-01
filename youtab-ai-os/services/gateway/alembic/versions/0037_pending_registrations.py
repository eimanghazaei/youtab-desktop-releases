"""Phase B.2 — pending_registrations + user profile columns.

Introduces the pre-signup pending-registration substrate for the
public POST /v1/auth/register + POST /v1/auth/verify flow (ADR-0016
email + OAuth-only auth, two-phase-commit pattern).

**Two changes in this migration** (cohesive: same feature):
1. CREATE TABLE ``pending_registrations`` — holds signup data
   (email + bcrypt password_hash + name + birth_date + company +
   6-digit code_hash + expiry + attempts) until the OTP is verified.
   Data becomes a real ``users`` row ONLY on successful verify.
2. ALTER TABLE ``users`` ADD COLUMN first_name, last_name, birth_date —
   so the profile persists after verification.

**Lifecycle**::

    POST /auth/register
      -> INSERT pending_registrations (email, password_hash, ...,
         code_hash, expires_at = NOW + 5 min)
      -> Send OTP email via existing SMTP relay direct@youtab.nl
      -> Return { pending_id }

    POST /auth/verify { pending_id, code }
      -> SELECT pending_registrations WHERE id = :pending_id
         AND expires_at > NOW
      -> Verify code_hash == sha256(code)
      -> Transaction:
           a. INSERT users (email, hashed_password, first_name,
              last_name, birth_date, full_name = "first last",
              email_verified = true, active = true)
           b. DELETE pending_registrations WHERE id = :pending_id
           c. INSERT auth_audit_log (kind='user_registered')
      -> Issue JWT + refresh session

**Partial UNIQUE on email** (WHERE not verified/expired) — only one
active pending row per email at a time. Prevents email-lockout attack.
Verified/expired rows retained for audit; cleaned periodically.

OWASP mapping:
* A02 — password hashed with bcrypt cost 12 before DB write. Code
        stored only as SHA-256 hash; plaintext never persisted.
* A04 — two-phase commit: no users row created until verification
        succeeds. Prevents DB pollution + email lockout attack.
* A07 — 5-attempt cap enforced at service layer. Rate limiting
        (per-IP + per-email) enforced at start.
* A09 — auth_audit_log entries for registration_started,
        registration_verified, registration_expired.

**SQL safety:** uses only ``op.create_table`` + ``op.create_index``
+ ``op.add_column`` + ``sa.CheckConstraint`` inline. No raw
``op.execute()``.

**Downgrade caveat.** Any pending_registrations rows and any user
profile data in the new columns are lost. Deliberate: signup flow
depends on the table's presence; downgrading it while active users
have first_name/last_name populated would silently drop profile data.
Fail-loud via schema removal.

Revision ID: 0037_pending_registrations
Revises: 0036_oauth_accounts
Create Date: 2026-07-05
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text


revision = "0037_pending_registrations"
down_revision = "0036_oauth_accounts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ------------------------------------------------------------------
    # 1. New table: pending_registrations
    # ------------------------------------------------------------------
    op.create_table(
        "pending_registrations",
        sa.Column("id", sa.String(), primary_key=True),
        # Denormalized from the target tenant (currently "public"
        # for self-signup, later per-org for invited signups).
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        # Email is stored as-is (lower-cased at app layer). Partial
        # UNIQUE below enforces one active pending per email.
        sa.Column("email", sa.String(length=320), nullable=False),
        # Bcrypt hash (cost 12). Plaintext password NEVER persisted.
        sa.Column("password_hash", sa.String(length=128), nullable=False),
        # User profile captured on register form.
        sa.Column("first_name", sa.String(length=128), nullable=False),
        sa.Column("last_name", sa.String(length=128), nullable=False),
        sa.Column("birth_date", sa.Date(), nullable=False),
        # Optional business context.
        sa.Column("company_name", sa.String(length=256), nullable=True),
        # 6-digit OTP as SHA-256 hash. Plaintext code NEVER persisted;
        # only sent to the user's email (SMTP relay handles delivery).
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
        # 'verified' = OTP succeeded, users row created + this row
        # marked for cleanup; 'expired' = TTL passed OR attempts
        # exhausted; 'abandoned' = admin-cancelled.
        sa.Column(
            "status",
            sa.String(length=16),
            nullable=False,
            server_default="pending",
        ),
        sa.Column(
            "verified_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        # SHA-256 of client IP + UA for audit correlation without
        # persisting the raw PII values (A09 defense in depth).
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
            "status IN ('pending', 'verified', 'expired', 'abandoned')",
            name="ck_pending_registrations_status_enum",
        ),
        # attempts must be non-negative. Service layer caps at 5.
        sa.CheckConstraint(
            "attempts >= 0",
            name="ck_pending_registrations_attempts_nonneg",
        ),
        # Verified rows must have verified_at timestamp for audit.
        sa.CheckConstraint(
            "(status != 'verified') OR (verified_at IS NOT NULL)",
            name="ck_pending_registrations_verified_audited",
        ),
    )

    # ---- Indexes ----------------------------------------------------
    # Hot path: TTL sweep + cleanup jobs scan by (status, expires_at).
    op.create_index(
        "ix_pending_registrations_status_expires",
        "pending_registrations",
        ["status", "expires_at"],
    )
    # Rate-limit lookup: "how many pending signups from this IP hash
    # in the last hour?"
    op.create_index(
        "ix_pending_registrations_ip_time",
        "pending_registrations",
        ["ip_hash", "created_at"],
    )
    # Multi-tenant scan.
    op.create_index(
        "ix_pending_registrations_org_status",
        "pending_registrations",
        ["org_id", "status"],
    )

    # Partial UNIQUE on email — only one ACTIVE pending row per email
    # at a time. Verified/expired/abandoned rows can coexist for audit
    # history. Both dialect-specific WHERE companions (Phase F #19
    # portability discipline, 0034/0035 pattern).
    op.create_index(
        "uq_pending_registrations_active_email",
        "pending_registrations",
        ["email"],
        unique=True,
        postgresql_where=text("status = 'pending'"),
        sqlite_where=text("status = 'pending'"),
    )

    # ------------------------------------------------------------------
    # 2. Extend users table with profile columns.
    # ------------------------------------------------------------------
    # All three nullable so existing rows (populated from admin-created
    # users, Phase 5.0 pattern) remain valid. New signups from B.2
    # flow always populate all three.
    op.add_column(
        "users",
        sa.Column("first_name", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "users",
        sa.Column("last_name", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "users",
        sa.Column("birth_date", sa.Date(), nullable=True),
    )


def downgrade() -> None:
    # Reverse of §2 first (columns removed before dependent tables).
    op.drop_column("users", "birth_date")
    op.drop_column("users", "last_name")
    op.drop_column("users", "first_name")

    # Reverse of §1 — partial UNIQUE + indexes + table.
    op.drop_index(
        "uq_pending_registrations_active_email",
        table_name="pending_registrations",
    )
    op.drop_index(
        "ix_pending_registrations_org_status",
        table_name="pending_registrations",
    )
    op.drop_index(
        "ix_pending_registrations_ip_time",
        table_name="pending_registrations",
    )
    op.drop_index(
        "ix_pending_registrations_status_expires",
        table_name="pending_registrations",
    )
    op.drop_table("pending_registrations")
