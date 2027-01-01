"""email verification substrate (Phase 5.B).

Self-managed email OTP under :mod:`app.email_verify`. Three new tables,
all tenant-scoped via ``org_id``:

* ``email_verifications`` — one row per *verified* (or in-flight) email
  address. Lifecycle: pending → verified | expired | denied | max_attempts.
* ``email_messages`` — every outbound message we hand off to the SMTP
  relay. Used for delivery telemetry + the bounce-correlation join key.
* ``email_bounces`` — bounces + complaints fed back by the relay's
  post-queue webhook. Drives the suppression list and the Phase 5.C
  intelligent-routing health-feedback loop.

OWASP-aligned:
* A02 — tokens stored only as SHA-256 hashes; never plaintext at rest.
* A07 — local attempt cap (defence in depth above SMTP rate limit).
* A09 — append-only ``email_messages`` + ``email_bounces`` for audit.

Revision ID: 0015_email_verification
Revises: 0014_phone_verification
Create Date: 2026-05-13
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0015_email_verification"
down_revision = "0014_phone_verification"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ------------------------------------------------------------------
    # email_verifications — durable lifecycle of one address per tenant.
    # ------------------------------------------------------------------
    op.create_table(
        "email_verifications",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column("user_id", sa.String(), nullable=True, index=True),
        sa.Column("email", sa.String(length=320), nullable=False, index=True),
        sa.Column("display_name", sa.String(length=128), nullable=True),
        sa.Column(
            "verified",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "verification_status",
            sa.String(),
            nullable=False,
            server_default="pending",
        ),
        sa.Column("verification_mode", sa.String(), nullable=False, server_default="otp"),
        # 'otp' | 'magic_link' (per-tenant flag, default OTP).
        sa.Column("provider", sa.String(), nullable=True),
        sa.Column("locale", sa.String(length=8), nullable=True),
        # SHA-256 of the OTP code or the magic-link token. Plaintext is
        # NEVER persisted.
        sa.Column("code_hash", sa.String(length=128), nullable=True),
        sa.Column(
            "started_at", sa.DateTime(timezone=True), nullable=True
        ),
        sa.Column(
            "expires_at", sa.DateTime(timezone=True), nullable=True
        ),
        sa.Column(
            "completed_at", sa.DateTime(timezone=True), nullable=True
        ),
        sa.Column(
            "attempts",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "last_attempt_at", sa.DateTime(timezone=True), nullable=True
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_email_verifications_org_email",
        "email_verifications",
        ["org_id", "email"],
        unique=True,
    )
    op.create_index(
        "ix_email_verifications_status",
        "email_verifications",
        ["org_id", "verification_status"],
    )

    # ------------------------------------------------------------------
    # email_messages — append-only outbound log. Joined to bounces by
    # ``message_id`` (the RFC 5322 Message-ID we set on the relay handoff).
    # ------------------------------------------------------------------
    op.create_table(
        "email_messages",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column("verification_id", sa.String(), nullable=True, index=True),
        sa.Column("message_id", sa.String(length=255), nullable=False, index=True),
        sa.Column("kind", sa.String(), nullable=False),
        # 'verification' | 'password_reset' | 'notification' | 'system'
        sa.Column("from_address", sa.String(length=320), nullable=False),
        sa.Column("to_address", sa.String(length=320), nullable=False),
        sa.Column("subject", sa.String(length=512), nullable=False),
        sa.Column("locale", sa.String(length=8), nullable=True),
        sa.Column("template", sa.String(length=64), nullable=True),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(), nullable=False, server_default="queued"),
        # 'queued' | 'sent' | 'bounced' | 'complained' | 'failed' | 'faked'
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "queued_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_email_messages_org_status_time",
        "email_messages",
        ["org_id", "status", "queued_at"],
    )

    # ------------------------------------------------------------------
    # email_bounces — bounce + complaint feed. Address gets auto-added
    # to a suppression view when ``hard=true`` so we stop trying.
    # ------------------------------------------------------------------
    op.create_table(
        "email_bounces",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column("message_id", sa.String(length=255), nullable=True, index=True),
        sa.Column("email", sa.String(length=320), nullable=False, index=True),
        sa.Column("kind", sa.String(), nullable=False),
        # 'hard_bounce' | 'soft_bounce' | 'complaint' | 'undeliverable'
        sa.Column(
            "hard",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("smtp_code", sa.String(length=8), nullable=True),
        sa.Column("diagnostic", sa.Text(), nullable=True),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_email_bounces_org_email",
        "email_bounces",
        ["org_id", "email"],
    )
    op.create_index(
        "ix_email_bounces_hard",
        "email_bounces",
        ["email", "hard"],
    )


def downgrade() -> None:
    op.drop_index("ix_email_bounces_hard", table_name="email_bounces")
    op.drop_index("ix_email_bounces_org_email", table_name="email_bounces")
    op.drop_table("email_bounces")

    op.drop_index("ix_email_messages_org_status_time", table_name="email_messages")
    op.drop_table("email_messages")

    op.drop_index(
        "ix_email_verifications_status", table_name="email_verifications"
    )
    op.drop_index(
        "ix_email_verifications_org_email", table_name="email_verifications"
    )
    op.drop_table("email_verifications")
