"""users: production auth — Phase 5.0.

Extends the legacy ``users`` table with the production authentication
column set (password lifecycle, lockout state, email verification,
last-login telemetry, MFA flag, soft-delete metadata) and adds three new
tables:

- ``user_sessions``          — refresh-token registry (SHA-256 hashes).
- ``auth_audit_log``         — append-only auth event log.
- ``password_reset_tokens``  — one-time bcrypt-hashed reset tokens.

All ``users`` additions are nullable / defaulted so the migration is
backward-compatible with existing rows. The legacy schema (``id``,
``org_id``, ``username``, ``hashed_password``, ``role``, ``active``)
is preserved verbatim.

Revision ID: 0012_db_users_production_auth
Revises: 0011_consent_policies
Create Date: 2026-05-12
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0012_db_users_production_auth"
down_revision = "0011_consent_policies"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ---- 1. Extend ``users`` with production columns -------------------
    op.add_column("users", sa.Column("email", sa.String(), nullable=True))
    op.add_column("users", sa.Column("full_name", sa.String(), nullable=True))
    op.add_column(
        "users",
        sa.Column(
            "password_changed_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.add_column(
        "users",
        sa.Column(
            "must_change_password",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )
    op.add_column(
        "users",
        sa.Column(
            "email_verified",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("true"),
        ),
    )
    op.add_column(
        "users",
        sa.Column("email_verified_at", sa.DateTime(timezone=True), nullable=True),
    )

    # Lockout
    op.add_column(
        "users",
        sa.Column(
            "locked", sa.Boolean(), nullable=False, server_default=sa.text("false")
        ),
    )
    op.add_column(
        "users", sa.Column("locked_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column("users", sa.Column("locked_reason", sa.String(), nullable=True))
    op.add_column(
        "users",
        sa.Column(
            "failed_login_count",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
    )
    op.add_column(
        "users",
        sa.Column("last_failed_login_at", sa.DateTime(timezone=True), nullable=True),
    )

    # Last-login telemetry
    op.add_column(
        "users", sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column("users", sa.Column("last_login_ip", sa.String(), nullable=True))
    op.add_column(
        "users", sa.Column("last_login_user_agent", sa.String(), nullable=True)
    )

    # MFA flag (TOTP enrolment in Phase 5.0.1)
    op.add_column(
        "users",
        sa.Column(
            "mfa_enabled",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )
    op.add_column(
        "users", sa.Column("mfa_secret_encrypted", sa.Text(), nullable=True)
    )
    op.add_column(
        "users", sa.Column("mfa_enrolled_at", sa.DateTime(timezone=True), nullable=True)
    )

    # Soft-delete + audit metadata
    op.add_column(
        "users", sa.Column("deactivated_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column(
        "users", sa.Column("deactivated_by_user_id", sa.String(), nullable=True)
    )
    op.add_column(
        "users",
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.add_column(
        "users",
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.add_column(
        "users", sa.Column("created_by_user_id", sa.String(), nullable=True)
    )

    op.create_index(
        "ix_users_org_username", "users", ["org_id", "username"], unique=True
    )
    op.create_index("ix_users_org_email", "users", ["org_id", "email"])
    op.create_index("ix_users_active", "users", ["active"])
    op.create_index("ix_users_role", "users", ["role"])

    # ---- 2. user_sessions ---------------------------------------------
    op.create_table(
        "user_sessions",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(),
            sa.ForeignKey("users.id"),
            nullable=False,
            index=True,
        ),
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column(
            "refresh_token_hash", sa.String(), nullable=False, unique=True, index=True
        ),
        sa.Column(
            "issued_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("device_label", sa.String(), nullable=True),
        sa.Column("ip_address", sa.String(), nullable=True),
        sa.Column("user_agent", sa.String(), nullable=True),
        sa.Column(
            "revoked",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
            index=True,
        ),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_reason", sa.String(), nullable=True),
    )
    op.create_index(
        "ix_user_sessions_user_active", "user_sessions", ["user_id", "revoked"]
    )

    # ---- 3. auth_audit_log --------------------------------------------
    op.create_table(
        "auth_audit_log",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column("user_id", sa.String(), nullable=True, index=True),
        sa.Column("kind", sa.String(), nullable=False, index=True),
        sa.Column("payload", sa.Text(), nullable=True),
        sa.Column("ip_address", sa.String(), nullable=True),
        sa.Column("user_agent", sa.String(), nullable=True),
        sa.Column("request_id", sa.String(), nullable=True),
        sa.Column("actor_user_id", sa.String(), nullable=True),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
            index=True,
        ),
    )
    op.create_index(
        "ix_auth_audit_org_kind_time",
        "auth_audit_log",
        ["org_id", "kind", "occurred_at"],
    )
    op.create_index(
        "ix_auth_audit_user_time", "auth_audit_log", ["user_id", "occurred_at"]
    )

    # ---- 4. password_reset_tokens -------------------------------------
    op.create_table(
        "password_reset_tokens",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(),
            sa.ForeignKey("users.id"),
            nullable=False,
            index=True,
        ),
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column(
            "token_hash", sa.String(), nullable=False, unique=True, index=True
        ),
        sa.Column(
            "issued_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("requested_ip", sa.String(), nullable=True),
        sa.Column("requested_user_agent", sa.String(), nullable=True),
    )
    op.create_index(
        "ix_password_reset_user_active",
        "password_reset_tokens",
        ["user_id", "consumed_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_password_reset_user_active", table_name="password_reset_tokens")
    op.drop_table("password_reset_tokens")

    op.drop_index("ix_auth_audit_user_time", table_name="auth_audit_log")
    op.drop_index("ix_auth_audit_org_kind_time", table_name="auth_audit_log")
    op.drop_table("auth_audit_log")

    op.drop_index("ix_user_sessions_user_active", table_name="user_sessions")
    op.drop_table("user_sessions")

    for idx in (
        "ix_users_role",
        "ix_users_active",
        "ix_users_org_email",
        "ix_users_org_username",
    ):
        op.drop_index(idx, table_name="users")

    for col in (
        "created_by_user_id",
        "updated_at",
        "created_at",
        "deactivated_by_user_id",
        "deactivated_at",
        "mfa_enrolled_at",
        "mfa_secret_encrypted",
        "mfa_enabled",
        "last_login_user_agent",
        "last_login_ip",
        "last_login_at",
        "last_failed_login_at",
        "failed_login_count",
        "locked_reason",
        "locked_at",
        "locked",
        "email_verified_at",
        "email_verified",
        "must_change_password",
        "password_changed_at",
        "full_name",
        "email",
    ):
        op.drop_column("users", col)
