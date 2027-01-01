"""Phase 5.D — MFA + recovery systems.

Three new tables:

* ``user_mfa_totp`` — one row per user, Fernet-encrypted TOTP secret.
  Enrolment lifecycle: pending → active → disabled. Stores
  failure_count for brute-force defense at the verification layer.

* ``user_recovery_codes`` — single-use recovery codes, bcrypt-hashed.
  Issued in batches of 10. Consumed atomically.

* ``mfa_step_up_grants`` — tracks recent successful MFA confirmations
  per scope (e.g. ``super_admin_action``). Sensitive endpoints
  require a valid grant within the configured window (default 5 min).

``password_reset_tokens`` from Phase 5.0 is REUSED for email-driven
password reset — no new table needed.

OWASP mapping:
* A02 — TOTP secrets Fernet-encrypted at rest; recovery codes
        bcrypt-hashed (cost 12); password reset tokens SHA-256-hashed.
* A04 — Step-up windows enforced at the route layer; cannot be
        bypassed by JWT alone.
* A07 — Local attempt cap on TOTP verification (5 failures → 10-min
        cooldown); password-reset rate-limited at 3 requests / address /
        hour, reused from the email_verify substrate.
* A09 — Every event flows through auth_audit_log (Phase 5.0).

Revision ID: 0017_mfa_and_password_reset
Revises: 0016_intelligent_routing
Create Date: 2026-05-13
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0017_mfa_and_password_reset"
down_revision = "0016_intelligent_routing"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ------------------------------------------------------------------
    # user_mfa_totp — one row per user.
    # ------------------------------------------------------------------
    op.create_table(
        "user_mfa_totp",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("user_id", sa.String(), nullable=False, unique=True, index=True),
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column("encrypted_secret", sa.Text(), nullable=False),
        # Fernet-encrypted 20-byte secret. Plaintext never persisted.
        sa.Column("status", sa.String(), nullable=False, server_default="pending"),
        # 'pending' (enrolled, not yet confirmed) | 'active' | 'disabled'
        sa.Column("issuer", sa.String(length=64), nullable=False, server_default="Youtab"),
        sa.Column("account_label", sa.String(length=320), nullable=False),
        sa.Column(
            "enrolment_started_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("enrolment_confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("disabled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "failure_count", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column("last_failure_at", sa.DateTime(timezone=True), nullable=True),
    )

    # ------------------------------------------------------------------
    # user_recovery_codes — single-use, bcrypt-hashed.
    # ------------------------------------------------------------------
    op.create_table(
        "user_recovery_codes",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("user_id", sa.String(), nullable=False, index=True),
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column("code_hash", sa.String(length=128), nullable=False),
        sa.Column("generation_batch_id", sa.String(), nullable=False, index=True),
        sa.Column(
            "generated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("consumed_ip", sa.String(), nullable=True),
    )
    op.create_index(
        "ix_user_recovery_codes_user_active",
        "user_recovery_codes",
        ["user_id", "consumed_at"],
    )

    # ------------------------------------------------------------------
    # mfa_step_up_grants — recent MFA confirmations by scope.
    # ------------------------------------------------------------------
    op.create_table(
        "mfa_step_up_grants",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("user_id", sa.String(), nullable=False, index=True),
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column("scope", sa.String(length=64), nullable=False, index=True),
        # 'login' | 'super_admin_action' | 'password_change' | ...
        sa.Column(
            "granted_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ip_address", sa.String(), nullable=True),
        sa.Column("user_agent", sa.String(), nullable=True),
    )
    op.create_index(
        "ix_step_up_user_scope_time",
        "mfa_step_up_grants",
        ["user_id", "scope", "expires_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_step_up_user_scope_time", table_name="mfa_step_up_grants"
    )
    op.drop_table("mfa_step_up_grants")

    op.drop_index(
        "ix_user_recovery_codes_user_active", table_name="user_recovery_codes"
    )
    op.drop_table("user_recovery_codes")

    op.drop_table("user_mfa_totp")
