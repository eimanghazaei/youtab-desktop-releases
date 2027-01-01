"""voice: phone-number verification metadata + OTP rate-limit table (Phase 5).

Extends ``verified_phone_numbers`` with the Twilio Verify v2 lifecycle
fields so a customer can prove ownership of their own phone number via
SMS OTP and then use it as caller-ID on outbound calls.

New columns on ``verified_phone_numbers``:
  - ``verification_status``   — pending | verified | expired | denied
  - ``verification_channel``  — 'sms' | 'call' | 'whatsapp' | 'email'
  - ``verification_service_sid`` — Twilio Verify Service SID
  - ``verification_request_sid`` — Twilio Verification SID (per OTP issue)
  - ``verification_started_at``  — when the OTP was sent
  - ``verification_completed_at`` — when the OTP was confirmed
  - ``verification_attempts``  — failed-code-attempts counter for throttle
  - ``last_verification_attempt_at``
  - ``country_code``           — ISO 3166-1 alpha-2 derived from E.164

New table ``phone_verification_attempts`` — append-only audit log of
every start / check call. Used by the rate limiter to enforce
"max 3 start requests per number per hour, max 5 check requests per
verification request".

Both tables are tenant-scoped via ``org_id``.

Revision ID: 0014_phone_verification
Revises: 0013_drop_legacy_users_username_key
Create Date: 2026-05-12
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0014_phone_verification"
down_revision = "0013_drop_legacy_users_username_key"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Extend verified_phone_numbers
    op.add_column(
        "verified_phone_numbers",
        sa.Column(
            "verification_status",
            sa.String(),
            nullable=False,
            server_default="pending",
        ),
    )
    op.add_column(
        "verified_phone_numbers",
        sa.Column("verification_channel", sa.String(), nullable=True),
    )
    op.add_column(
        "verified_phone_numbers",
        sa.Column("verification_service_sid", sa.String(), nullable=True),
    )
    op.add_column(
        "verified_phone_numbers",
        sa.Column("verification_request_sid", sa.String(), nullable=True),
    )
    op.add_column(
        "verified_phone_numbers",
        sa.Column(
            "verification_started_at", sa.DateTime(timezone=True), nullable=True
        ),
    )
    op.add_column(
        "verified_phone_numbers",
        sa.Column(
            "verification_completed_at", sa.DateTime(timezone=True), nullable=True
        ),
    )
    op.add_column(
        "verified_phone_numbers",
        sa.Column(
            "verification_attempts",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
    )
    op.add_column(
        "verified_phone_numbers",
        sa.Column(
            "last_verification_attempt_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )
    op.add_column(
        "verified_phone_numbers",
        sa.Column("country_code", sa.String(length=2), nullable=True),
    )
    op.create_index(
        "ix_verified_phone_status",
        "verified_phone_numbers",
        ["org_id", "verification_status"],
    )

    # phone_verification_attempts — rate-limit + audit log
    op.create_table(
        "phone_verification_attempts",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("org_id", sa.String(), nullable=False, index=True),
        sa.Column("user_id", sa.String(), nullable=True, index=True),
        sa.Column("phone_number", sa.String(), nullable=False, index=True),
        sa.Column("kind", sa.String(), nullable=False),
        # 'start' | 'check_success' | 'check_failure' | 'expired' | 'denied'
        sa.Column("channel", sa.String(), nullable=True),
        sa.Column("verification_request_sid", sa.String(), nullable=True),
        sa.Column("error_code", sa.String(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("ip_address", sa.String(), nullable=True),
        sa.Column("user_agent", sa.String(), nullable=True),
        sa.Column("request_id", sa.String(), nullable=True),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_pva_org_number_time",
        "phone_verification_attempts",
        ["org_id", "phone_number", "occurred_at"],
    )
    op.create_index(
        "ix_pva_kind_time",
        "phone_verification_attempts",
        ["kind", "occurred_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_pva_kind_time", table_name="phone_verification_attempts")
    op.drop_index("ix_pva_org_number_time", table_name="phone_verification_attempts")
    op.drop_table("phone_verification_attempts")

    op.drop_index("ix_verified_phone_status", table_name="verified_phone_numbers")
    for col in (
        "country_code",
        "last_verification_attempt_at",
        "verification_attempts",
        "verification_completed_at",
        "verification_started_at",
        "verification_request_sid",
        "verification_service_sid",
        "verification_channel",
        "verification_status",
    ):
        op.drop_column("verified_phone_numbers", col)
