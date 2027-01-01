"""Add durable MFA recovery notification intent and delivery evidence.

Revision ID: 0081_mfa_recovery_outbox
Revises: 0080_effect_intent_admission
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0081_mfa_recovery_outbox"
down_revision = "0080_effect_intent_admission"
branch_labels = None
depends_on = None

MFA_RECOVERY_NOTIFICATION_TRIGGER_DDL = """
CREATE FUNCTION guard_mfa_recovery_notification_update() RETURNS trigger AS $$
BEGIN
    IF (NEW.id, NEW.recovery_request_id, NEW.org_id, NEW.target_user_id,
        NEW.recipient, NEW.subject, NEW.text_body, NEW.message_id,
        NEW.idempotency_key, NEW.created_at)
       IS DISTINCT FROM
       (OLD.id, OLD.recovery_request_id, OLD.org_id, OLD.target_user_id,
        OLD.recipient, OLD.subject, OLD.text_body, OLD.message_id,
        OLD.idempotency_key, OLD.created_at)
    THEN
        RAISE EXCEPTION 'MFA recovery notification identity is immutable';
    END IF;

    IF NOT (
        (OLD.status = 'pending' AND NEW.status = 'sending'
            AND NEW.attempt_count = OLD.attempt_count + 1) OR
        (OLD.status = 'failed' AND NEW.status = 'sending'
            AND NEW.attempt_count = OLD.attempt_count + 1) OR
        (OLD.status = 'sending'
            AND NEW.status IN ('sent','failed','accepted_commit_unknown')
            AND NEW.attempt_count = OLD.attempt_count) OR
        (OLD.status = 'accepted_commit_unknown' AND NEW.status = 'sent'
            AND NEW.attempt_count = OLD.attempt_count)
    ) THEN
        RAISE EXCEPTION 'MFA recovery notification transition is not monotonic';
    END IF;

    IF (OLD.provider_message_id IS NOT NULL
        AND NEW.provider_message_id IS DISTINCT FROM OLD.provider_message_id)
       OR (OLD.accepted_at IS NOT NULL
        AND NEW.accepted_at IS DISTINCT FROM OLD.accepted_at)
       OR (OLD.sent_at IS NOT NULL
        AND NEW.sent_at IS DISTINCT FROM OLD.sent_at)
    THEN
        RAISE EXCEPTION 'MFA recovery notification evidence is immutable';
    END IF;

    NEW.updated_at = GREATEST(
        clock_timestamp(),
        OLD.updated_at + interval '1 microsecond'
    );
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER trg_mfa_recovery_notification_update
BEFORE UPDATE ON mfa_recovery_notification_outbox
FOR EACH ROW EXECUTE FUNCTION guard_mfa_recovery_notification_update();
"""


def upgrade() -> None:
    op.create_unique_constraint(
        "uq_mfa_recovery_request_tenant_target",
        "mfa_recovery_requests",
        ["id", "org_id", "target_user_id"],
    )
    op.create_table(
        "mfa_recovery_notification_outbox",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "recovery_request_id",
            sa.String(),
            nullable=True,
            unique=True,
        ),
        sa.Column("org_id", sa.String(), nullable=False),
        sa.Column("target_user_id", sa.String(), nullable=False),
        sa.Column("idempotency_key", sa.String(160), nullable=False, unique=True),
        sa.Column("recipient", sa.String(320), nullable=False),
        sa.Column("subject", sa.String(255), nullable=False),
        sa.Column("text_body", sa.Text(), nullable=False),
        sa.Column("message_id", sa.String(255), nullable=False, unique=True),
        sa.Column("status", sa.String(32), nullable=False, server_default="pending"),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("provider_message_id", sa.String(255), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("accepted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "status IN ('pending','sending','sent','failed','accepted_commit_unknown')",
            name="ck_mfa_recovery_notification_status",
        ),
        sa.CheckConstraint(
            "attempt_count >= 0",
            name="ck_mfa_recovery_notification_attempt_count",
        ),
        sa.CheckConstraint(
            "status <> 'sent' OR (provider_message_id IS NOT NULL "
            "AND accepted_at IS NOT NULL AND sent_at IS NOT NULL)",
            name="ck_mfa_recovery_notification_sent_evidence",
        ),
        sa.CheckConstraint(
            "(provider_message_id IS NULL) = (accepted_at IS NULL)",
            name="ck_mfa_recovery_notification_acceptance_pair",
        ),
        sa.CheckConstraint(
            "provider_message_id IS NULL OR " "status IN ('accepted_commit_unknown','sent')",
            name="ck_mfa_recovery_notification_acceptance_state",
        ),
        sa.CheckConstraint(
            "sent_at IS NULL OR status = 'sent'",
            name="ck_mfa_recovery_notification_sent_state",
        ),
        sa.CheckConstraint(
            "(status = 'pending' AND attempt_count = 0) OR "
            "(status <> 'pending' AND attempt_count >= 1)",
            name="ck_mfa_recovery_notification_attempt_state",
        ),
        sa.ForeignKeyConstraint(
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
    op.create_index(
        "ix_mfa_recovery_notification_tenant_status",
        "mfa_recovery_notification_outbox",
        ["org_id", "target_user_id", "status"],
    )
    op.execute(sa.text(MFA_RECOVERY_NOTIFICATION_TRIGGER_DDL))


def downgrade() -> None:
    retained = int(
        op.get_bind()
        .execute(sa.text("SELECT count(*) FROM mfa_recovery_notification_outbox"))
        .scalar_one()
    )
    if retained:
        raise RuntimeError("0081 downgrade refused: MFA recovery notification evidence is retained")
    op.execute(
        sa.text(
            "DROP TRIGGER IF EXISTS trg_mfa_recovery_notification_update "
            "ON mfa_recovery_notification_outbox; "
            "DROP FUNCTION IF EXISTS guard_mfa_recovery_notification_update();"
        )
    )
    op.drop_index(
        "ix_mfa_recovery_notification_tenant_status",
        table_name="mfa_recovery_notification_outbox",
    )
    op.drop_table("mfa_recovery_notification_outbox")
    op.drop_constraint(
        "uq_mfa_recovery_request_tenant_target",
        "mfa_recovery_requests",
        type_="unique",
    )
