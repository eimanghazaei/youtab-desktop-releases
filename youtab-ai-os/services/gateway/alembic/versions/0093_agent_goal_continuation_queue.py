"""Durable Agent continuation outbox and pre-effect iteration journal.

Revision ID: 0093_agent_continuation_queue
Revises: 0092_private_ws_backfill

The queue row is published in the same transaction as its continuation
checkpoint.  The iteration journal is written before provider/tool work so a
replacement worker can reconcile a typed effect receipt without repeating the
effect or charging the iteration twice.
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0093_agent_continuation_queue"
down_revision = "0092_private_ws_backfill"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_unique_constraint(
        "uq_agent_goal_evidence_identity",
        "agent_goal_evidence",
        ["id", "run_id", "tenant_id", "user_id"],
    )
    op.create_table(
        "agent_goal_iteration_work",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("attempt_number", sa.SmallInteger(), nullable=False),
        sa.Column("iteration_number", sa.Integer(), nullable=False),
        sa.Column("authority_epoch", sa.Integer(), nullable=False),
        sa.Column("state", sa.String(24), nullable=False),
        sa.Column("effect_idempotency_key", sa.String(128), nullable=False),
        sa.Column("reserved_cost_microunits", sa.BigInteger(), nullable=False),
        sa.Column("reserved_input_tokens", sa.BigInteger(), nullable=False),
        sa.Column("reserved_output_tokens", sa.BigInteger(), nullable=False),
        sa.Column("effect_intent_id", sa.String(64), nullable=True),
        sa.Column("effect_receipt_id", sa.String(64), nullable=True),
        sa.Column("effect_evidence_digest", sa.String(64), nullable=True),
        sa.Column("observation_digest", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            name="fk_agent_goal_iteration_work_run_identity",
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint(
            "run_id", "iteration_number", name="uq_agent_goal_iteration_work_frontier"
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "user_id",
            "effect_idempotency_key",
            name="uq_agent_goal_iteration_effect_key",
        ),
        sa.CheckConstraint(
            "attempt_number >= 1 AND iteration_number >= 1 AND authority_epoch >= 1",
            name="ck_agent_goal_iteration_work_identity",
        ),
        sa.CheckConstraint(
            "state IN ('reserved','observed','checkpointed')",
            name="ck_agent_goal_iteration_work_state",
        ),
        sa.CheckConstraint(
            "reserved_cost_microunits >= 0 AND reserved_input_tokens >= 0 "
            "AND reserved_output_tokens >= 0",
            name="ck_agent_goal_iteration_work_budget",
        ),
        sa.CheckConstraint(
            "(effect_intent_id IS NULL AND effect_receipt_id IS NULL "
            "AND effect_evidence_digest IS NULL) OR "
            "(effect_intent_id IS NOT NULL AND effect_receipt_id IS NOT NULL "
            "AND effect_evidence_digest ~ '^[0-9a-f]{64}$')",
            name="ck_agent_goal_iteration_effect_binding",
        ),
        sa.CheckConstraint(
            "(state = 'reserved' AND observation_digest IS NULL) OR "
            "(state IN ('observed','checkpointed') "
            "AND observation_digest ~ '^[0-9a-f]{64}$')",
            name="ck_agent_goal_iteration_observation",
        ),
    )
    op.create_index(
        "ix_agent_goal_iteration_work_run_state",
        "agent_goal_iteration_work",
        ["run_id", "state"],
    )

    op.create_table(
        "agent_goal_queue",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("stage_number", sa.Integer(), nullable=False),
        sa.Column("attempt_number", sa.SmallInteger(), nullable=False),
        sa.Column("checkpoint_evidence_id", sa.String(64), nullable=False),
        sa.Column("checkpoint_digest", sa.String(64), nullable=False),
        sa.Column("reason_code", sa.String(48), nullable=False),
        sa.Column("signing_key_version", sa.Integer(), nullable=False),
        sa.Column("authority_epoch", sa.Integer(), nullable=False),
        sa.Column("goal_digest", sa.String(64), nullable=False),
        sa.Column("idempotency_key", sa.String(128), nullable=False),
        sa.Column("parent_run_id", sa.String(64), nullable=True),
        sa.Column("spawn_depth", sa.Integer(), nullable=False),
        sa.Column("iteration_frontier", sa.Integer(), nullable=False),
        sa.Column("cost_microunits", sa.BigInteger(), nullable=False),
        sa.Column("input_tokens", sa.BigInteger(), nullable=False),
        sa.Column("output_tokens", sa.BigInteger(), nullable=False),
        sa.Column("contract_payload", sa.JSON(), nullable=False),
        sa.Column("executor_payload_ciphertext", sa.Text(), nullable=True),
        sa.Column("executor_payload_digest", sa.String(64), nullable=True),
        sa.Column("previous_envelope_digest", sa.String(64), nullable=False),
        sa.Column("envelope_digest", sa.String(64), nullable=False),
        sa.Column("envelope_signature", sa.String(64), nullable=False),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("delivery_attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("lease_owner", sa.String(128), nullable=True),
        sa.Column("lease_token", sa.String(64), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            name="fk_agent_goal_queue_run_identity",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["checkpoint_evidence_id", "run_id", "tenant_id", "user_id"],
            [
                "agent_goal_evidence.id",
                "agent_goal_evidence.run_id",
                "agent_goal_evidence.tenant_id",
                "agent_goal_evidence.user_id",
            ],
            name="fk_agent_goal_queue_checkpoint_evidence",
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint("run_id", "stage_number", name="uq_agent_goal_queue_stage"),
        sa.CheckConstraint(
            "stage_number >= 2 AND attempt_number >= 1 AND signing_key_version >= 1 "
            "AND authority_epoch >= 1 "
            "AND spawn_depth >= 0 AND iteration_frontier >= 0 AND delivery_attempts >= 0",
            name="ck_agent_goal_queue_counters",
        ),
        sa.CheckConstraint(
            "state IN ('pending','leased','completed','refused')",
            name="ck_agent_goal_queue_state",
        ),
        sa.CheckConstraint(
            "(state = 'pending' AND lease_owner IS NULL AND lease_token IS NULL "
            "AND lease_expires_at IS NULL AND completed_at IS NULL) OR "
            "(state = 'leased' AND lease_owner IS NOT NULL AND lease_token IS NOT NULL "
            "AND lease_expires_at IS NOT NULL AND completed_at IS NULL) OR "
            "(state IN ('completed','refused') AND lease_owner IS NULL AND lease_token IS NULL "
            "AND lease_expires_at IS NULL AND completed_at IS NOT NULL)",
            name="ck_agent_goal_queue_lease_shape",
        ),
        sa.CheckConstraint(
            "checkpoint_digest ~ '^[0-9a-f]{64}$' "
            "AND goal_digest ~ '^[0-9a-f]{64}$' "
            "AND previous_envelope_digest ~ '^[0-9a-f]{64}$' "
            "AND envelope_digest ~ '^[0-9a-f]{64}$' "
            "AND envelope_signature ~ '^[0-9a-f]{64}$'",
            name="ck_agent_goal_queue_digests",
        ),
        sa.CheckConstraint(
            "(executor_payload_ciphertext IS NULL AND executor_payload_digest IS NULL) OR "
            "(executor_payload_ciphertext IS NOT NULL "
            "AND executor_payload_digest ~ '^[0-9a-f]{64}$')",
            name="ck_agent_goal_queue_executor_payload",
        ),
    )
    op.create_index(
        "ix_agent_goal_queue_poll",
        "agent_goal_queue",
        ["state", "available_at", "lease_expires_at"],
    )
    op.execute(
        sa.text("""
        CREATE FUNCTION guard_agent_goal_queue_envelope() RETURNS trigger AS $$
        BEGIN
            IF TG_OP = 'DELETE' THEN
                RAISE EXCEPTION 'agent goal continuation envelopes are retained';
            END IF;
            IF (NEW.id, NEW.run_id, NEW.tenant_id, NEW.user_id, NEW.stage_number,
                NEW.attempt_number, NEW.checkpoint_evidence_id, NEW.checkpoint_digest,
                NEW.reason_code, NEW.signing_key_version, NEW.authority_epoch,
                NEW.goal_digest, NEW.idempotency_key,
                NEW.parent_run_id, NEW.spawn_depth, NEW.iteration_frontier,
                NEW.cost_microunits, NEW.input_tokens, NEW.output_tokens,
                NEW.contract_payload::text, NEW.executor_payload_ciphertext,
                NEW.executor_payload_digest, NEW.previous_envelope_digest,
                NEW.envelope_digest, NEW.envelope_signature, NEW.created_at)
               IS DISTINCT FROM
               (OLD.id, OLD.run_id, OLD.tenant_id, OLD.user_id, OLD.stage_number,
                OLD.attempt_number, OLD.checkpoint_evidence_id, OLD.checkpoint_digest,
                OLD.reason_code, OLD.signing_key_version, OLD.authority_epoch,
                OLD.goal_digest, OLD.idempotency_key,
                OLD.parent_run_id, OLD.spawn_depth, OLD.iteration_frontier,
                OLD.cost_microunits, OLD.input_tokens, OLD.output_tokens,
                OLD.contract_payload::text, OLD.executor_payload_ciphertext,
                OLD.executor_payload_digest, OLD.previous_envelope_digest,
                OLD.envelope_digest, OLD.envelope_signature, OLD.created_at)
            THEN
                RAISE EXCEPTION 'agent goal continuation envelope is immutable';
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        CREATE TRIGGER trg_agent_goal_queue_envelope
        BEFORE UPDATE OR DELETE ON agent_goal_queue
        FOR EACH ROW EXECUTE FUNCTION guard_agent_goal_queue_envelope();
        """)
    )


def downgrade() -> None:
    retained = int(
        op.get_bind()
        .execute(
            sa.text(
                "SELECT (SELECT count(*) FROM agent_goal_queue) + "
                "(SELECT count(*) FROM agent_goal_iteration_work)"
            )
        )
        .scalar_one()
    )
    if retained:
        raise RuntimeError(
            "0093 downgrade refused: continuation delivery or effect reconciliation evidence exists"
        )
    # Remove the table trigger while its function still exists. Dropping the
    # function first leaves PostgreSQL trying to resolve a missing trigger
    # function during later table teardown on some server versions.
    # A metadata-created/stamped sandbox has the table but not migration-owned
    # triggers/functions.  Downgrade must remain valid for both that CI shape
    # and a database built through the genuine migration chain.
    op.execute("DROP TRIGGER IF EXISTS trg_agent_goal_queue_envelope ON agent_goal_queue")
    op.drop_index("ix_agent_goal_queue_poll", table_name="agent_goal_queue")
    op.drop_table("agent_goal_queue")
    op.execute("DROP FUNCTION IF EXISTS guard_agent_goal_queue_envelope()")
    op.drop_index("ix_agent_goal_iteration_work_run_state", table_name="agent_goal_iteration_work")
    op.drop_table("agent_goal_iteration_work")
    op.drop_constraint("uq_agent_goal_evidence_identity", "agent_goal_evidence", type_="unique")
