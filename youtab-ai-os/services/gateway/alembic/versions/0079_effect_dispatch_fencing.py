"""Fence effect dispatch transitions and exact approval/adapter identity.

Revision ID: 0079_effect_dispatch_fencing
Revises: 0078_superadmin_control_records
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0079_effect_dispatch_fencing"
down_revision = "0078_superadmin_control_records"
branch_labels = None
depends_on = None


def upgrade() -> None:
    retained_receipts = int(
        op.get_bind().execute(sa.text("SELECT count(*) FROM effect_receipts")).scalar_one()
    )
    if retained_receipts:
        raise RuntimeError(
            "0079 upgrade refused: existing receipts lack reconstructable observation evidence"
        )
    op.add_column(
        "effect_receipts",
        sa.Column("receipt_number", sa.SmallInteger(), nullable=False, server_default="1"),
    )
    op.add_column(
        "effect_receipts", sa.Column("provider_operation_ref_digest", sa.String(64), nullable=True)
    )
    op.add_column("effect_receipts", sa.Column("observation_digest", sa.String(64), nullable=False))
    op.create_check_constraint(
        "ck_effect_receipt_number", "effect_receipts", "receipt_number BETWEEN 1 AND 1000"
    )
    op.create_check_constraint(
        "ck_effect_receipt_provider_operation_digest",
        "effect_receipts",
        "provider_operation_ref_digest IS NULL OR "
        "provider_operation_ref_digest ~ '^[0-9a-f]{64}$'",
    )
    op.create_check_constraint(
        "ck_effect_receipt_observation_digest",
        "effect_receipts",
        "observation_digest ~ '^[0-9a-f]{64}$'",
    )
    op.drop_constraint("ck_effect_receipt_kind", "effect_receipts", type_="check")
    op.drop_constraint("ck_effect_receipt_kind_outcome", "effect_receipts", type_="check")
    op.create_check_constraint(
        "ck_effect_receipt_kind",
        "effect_receipts",
        "receipt_kind IN ('dispatch_result','indeterminate_classification',"
        "'reconciliation','postcondition')",
    )
    op.create_check_constraint(
        "ck_effect_receipt_kind_outcome",
        "effect_receipts",
        "(receipt_kind IN ('dispatch_result','reconciliation') "
        "AND outcome IN ('applied','not_applied','unknown')) OR "
        "(receipt_kind = 'indeterminate_classification' AND outcome = 'unknown') OR "
        "(receipt_kind = 'postcondition' "
        "AND outcome IN ('verified','rejected','inconclusive'))",
    )
    op.create_unique_constraint(
        "uq_effect_intent_adapter_identity",
        "effect_intents",
        ["id", "tenant_id", "adapter_id", "adapter_version"],
    )
    op.create_index(
        "ux_effect_intent_approval_once",
        "effect_intents",
        ["approval_decision_id"],
        unique=True,
        postgresql_where=sa.text("approval_decision_id IS NOT NULL"),
    )
    op.create_foreign_key(
        "fk_effect_receipt_exact_adapter",
        "effect_receipts",
        "effect_intents",
        ["intent_id", "tenant_id", "adapter_name", "adapter_version"],
        ["id", "tenant_id", "adapter_id", "adapter_version"],
        ondelete="RESTRICT",
    )
    op.create_check_constraint(
        "ck_effect_attempt_closed_dispatch_resolved",
        "effect_attempts",
        "state <> 'closed' OR terminal_outcome IN ('applied','not_applied')",
    )
    op.execute(
        sa.text("""
        CREATE OR REPLACE FUNCTION guard_effect_attempt_mutation() RETURNS trigger AS $$
        BEGIN
            IF TG_OP = 'DELETE' THEN
                RAISE EXCEPTION 'effect attempts are retained';
            END IF;
            IF OLD.state = 'closed' THEN
                RAISE EXCEPTION 'closed effect attempts are immutable';
            END IF;
            IF (NEW.id, NEW.intent_id, NEW.tenant_id, NEW.compensation_id, NEW.operation_kind,
                NEW.attempt_number, NEW.claim_version, NEW.lease_owner, NEW.lease_token,
                NEW.kill_switch_version, NEW.authority_checked_at, NEW.started_at)
               IS DISTINCT FROM
               (OLD.id, OLD.intent_id, OLD.tenant_id, OLD.compensation_id, OLD.operation_kind,
                OLD.attempt_number, OLD.claim_version, OLD.lease_owner, OLD.lease_token,
                OLD.kill_switch_version, OLD.authority_checked_at, OLD.started_at)
            THEN
                RAISE EXCEPTION 'effect attempt authority and fencing identity is immutable';
            END IF;
            IF OLD.dispatch_started_at IS NOT NULL
               AND NEW.dispatch_started_at IS DISTINCT FROM OLD.dispatch_started_at
            THEN
                RAISE EXCEPTION 'effect dispatch watermark is immutable';
            END IF;
            IF OLD.dispatch_started_at IS NULL AND NEW.dispatch_started_at IS NOT NULL
               AND NOT (OLD.state = 'claimed' AND NEW.state = 'dispatching')
            THEN
                RAISE EXCEPTION 'effect dispatch watermark requires claimed to dispatching';
            END IF;
            IF NEW.state IS DISTINCT FROM OLD.state AND NOT (
                (OLD.state = 'claimed' AND NEW.state = 'dispatching') OR
                (OLD.state = 'dispatching' AND NEW.state IN ('unknown','closed')) OR
                (OLD.state = 'unknown' AND NEW.state = 'closed')
            ) THEN
                RAISE EXCEPTION 'effect attempt state transition is not monotonic';
            END IF;
            IF NEW.lease_expires_at < OLD.lease_expires_at
               OR NEW.heartbeat_at < OLD.heartbeat_at
               OR NEW.updated_at < OLD.updated_at
            THEN
                RAISE EXCEPTION 'effect attempt clocks cannot move backwards';
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """)
    )


def downgrade() -> None:
    bind = op.get_bind()
    retained = int(
        bind.execute(
            sa.text(
                "SELECT (SELECT count(*) FROM effect_intents) + "
                "(SELECT count(*) FROM effect_attempts) + "
                "(SELECT count(*) FROM effect_receipts)"
            )
        ).scalar_one()
    )
    if retained:
        raise RuntimeError("0079 downgrade refused: fenced effect evidence must not be weakened")
    op.drop_constraint("ck_effect_receipt_observation_digest", "effect_receipts", type_="check")
    op.drop_constraint(
        "ck_effect_receipt_provider_operation_digest", "effect_receipts", type_="check"
    )
    op.drop_constraint("ck_effect_receipt_number", "effect_receipts", type_="check")
    op.drop_column("effect_receipts", "observation_digest")
    op.drop_column("effect_receipts", "provider_operation_ref_digest")
    op.drop_column("effect_receipts", "receipt_number")
    op.drop_constraint("ck_effect_receipt_kind_outcome", "effect_receipts", type_="check")
    op.drop_constraint("ck_effect_receipt_kind", "effect_receipts", type_="check")
    op.create_check_constraint(
        "ck_effect_receipt_kind",
        "effect_receipts",
        "receipt_kind IN ('dispatch_result','reconciliation','postcondition')",
    )
    op.create_check_constraint(
        "ck_effect_receipt_kind_outcome",
        "effect_receipts",
        "(receipt_kind IN ('dispatch_result','reconciliation') "
        "AND outcome IN ('applied','not_applied','unknown')) OR "
        "(receipt_kind = 'postcondition' "
        "AND outcome IN ('verified','rejected','inconclusive'))",
    )
    op.execute(
        sa.text("""
        CREATE OR REPLACE FUNCTION guard_effect_attempt_mutation() RETURNS trigger AS $$
        BEGIN
            IF TG_OP = 'DELETE' THEN RAISE EXCEPTION 'effect attempts are retained';
            END IF;
            IF OLD.state = 'closed' THEN RAISE EXCEPTION 'closed effect attempts are immutable';
            END IF;
            IF (NEW.id, NEW.intent_id, NEW.tenant_id, NEW.compensation_id, NEW.operation_kind,
                NEW.attempt_number, NEW.kill_switch_version, NEW.authority_checked_at, NEW.started_at)
               IS DISTINCT FROM
               (OLD.id, OLD.intent_id, OLD.tenant_id, OLD.compensation_id, OLD.operation_kind,
                OLD.attempt_number, OLD.kill_switch_version, OLD.authority_checked_at, OLD.started_at)
            THEN RAISE EXCEPTION 'effect attempt authority identity is immutable';
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """)
    )
    op.drop_constraint(
        "ck_effect_attempt_closed_dispatch_resolved", "effect_attempts", type_="check"
    )
    op.drop_constraint("fk_effect_receipt_exact_adapter", "effect_receipts", type_="foreignkey")
    op.drop_index("ux_effect_intent_approval_once", table_name="effect_intents")
    op.drop_constraint("uq_effect_intent_adapter_identity", "effect_intents", type_="unique")
