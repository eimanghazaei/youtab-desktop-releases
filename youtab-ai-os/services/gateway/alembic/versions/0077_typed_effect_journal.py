"""Install the dormant typed external-effect authority journal.

Revision ID: 0077_typed_effect_journal
Revises: 0076_no_implicit_plan_price
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0077_typed_effect_journal"
down_revision = "0076_no_implicit_plan_price"
branch_labels = None
depends_on = None

_SHA256 = r"^[0-9a-f]{64}$"


def _immutable_trigger(table: str) -> None:
    op.execute(
        sa.text(
            f"""
            CREATE FUNCTION reject_{table}_mutation() RETURNS trigger AS $$
            BEGIN
                RAISE EXCEPTION '{table} is retained immutable evidence';
            END;
            $$ LANGUAGE plpgsql;
            CREATE TRIGGER trg_{table}_immutable
            BEFORE UPDATE OR DELETE ON {table}
            FOR EACH ROW EXECUTE FUNCTION reject_{table}_mutation();
            """
        )
    )


def upgrade() -> None:
    op.add_column("loop_checkpoint", sa.Column("authority_epoch", sa.String(128), nullable=True))
    op.add_column(
        "loop_checkpoint",
        sa.Column("approval_expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column("approval_decision", sa.Column("authority_epoch", sa.String(128), nullable=True))
    op.add_column(
        "approval_decision",
        sa.Column("approval_expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.drop_constraint("ck_approval_decision_effect_binding", "approval_decision", type_="check")
    op.create_check_constraint(
        "ck_approval_decision_effect_binding",
        "approval_decision",
        "(effect_digest IS NULL AND policy_epoch IS NULL AND authority_epoch IS NULL "
        "AND approval_expires_at IS NULL) OR "
        "(length(effect_digest) = 64 AND effect_digest ~ '^[0-9a-f]{64}$' "
        "AND policy_epoch IS NOT NULL AND ("
        "(authority_epoch IS NULL AND approval_expires_at IS NULL) OR "
        "(authority_epoch IS NOT NULL AND approval_expires_at IS NOT NULL "
        "AND decision = 'approved')))",
    )
    op.create_unique_constraint(
        "uq_approval_decision_effect_authority",
        "approval_decision",
        [
            "decision_id",
            "tenant_id",
            "checkpoint_id",
            "decision",
            "decided_by_user_id",
            "effect_digest",
            "policy_epoch",
            "authority_epoch",
            "approval_expires_at",
        ],
    )

    op.create_table(
        "effect_intents",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("principal_user_id", sa.String(64), nullable=False),
        sa.Column("actor_kind", sa.String(16), nullable=False),
        sa.Column("actor_id", sa.String(128), nullable=False),
        sa.Column("agent_id", sa.String(128), nullable=True),
        sa.Column("agent_goal_run_id", sa.String(64), nullable=True),
        sa.Column("delegation_lease_id", sa.String(128), nullable=False),
        sa.Column("delegation_epoch", sa.String(128), nullable=False),
        sa.Column("effect_kind", sa.String(64), nullable=False),
        sa.Column("schema_id", sa.String(128), nullable=False),
        sa.Column("schema_version", sa.String(64), nullable=False),
        sa.Column("resource_ref", sa.String(256), nullable=False),
        sa.Column("arguments_ref", sa.String(256), nullable=False),
        sa.Column("arguments_digest", sa.String(64), nullable=False),
        sa.Column("capability", sa.String(128), nullable=False),
        sa.Column("authority_epoch", sa.String(128), nullable=False),
        sa.Column("policy_epoch", sa.String(128), nullable=False),
        sa.Column("adapter_id", sa.String(128), nullable=False),
        sa.Column("adapter_version", sa.String(64), nullable=False),
        sa.Column("credential_scope_ref", sa.String(128), nullable=False),
        sa.Column("risk", sa.String(16), nullable=False),
        sa.Column("budget_microunits", sa.BigInteger(), nullable=False),
        sa.Column("preconditions_ref", sa.String(256), nullable=False),
        sa.Column("preconditions_digest", sa.String(64), nullable=False),
        sa.Column("postconditions_ref", sa.String(256), nullable=False),
        sa.Column("postconditions_digest", sa.String(64), nullable=False),
        sa.Column("reversibility", sa.String(24), nullable=False),
        sa.Column("approval_required", sa.Boolean(), nullable=False),
        sa.Column("approval_checkpoint_id", sa.String(64), nullable=True),
        sa.Column("approval_decision_id", sa.String(64), nullable=True),
        sa.Column("approval_decision_kind", sa.String(32), nullable=True),
        sa.Column("approval_reviewer_user_id", sa.String(64), nullable=True),
        sa.Column("approval_effect_digest", sa.String(64), nullable=True),
        sa.Column("approval_policy_epoch", sa.String(128), nullable=True),
        sa.Column("approval_authority_epoch", sa.String(128), nullable=True),
        sa.Column("approval_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("idempotency_key", sa.String(128), nullable=False),
        sa.Column("intent_digest", sa.String(64), nullable=False),
        sa.Column("max_attempts", sa.SmallInteger(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("id", "tenant_id", name="uq_effect_intent_tenant_identity"),
        sa.UniqueConstraint(
            "id", "tenant_id", "principal_user_id", name="uq_effect_intent_actor_identity"
        ),
        sa.UniqueConstraint(
            "id", "tenant_id", "reversibility", name="uq_effect_intent_reversibility_identity"
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "actor_kind",
            "actor_id",
            "idempotency_key",
            name="uq_effect_intent_actor_idempotency",
        ),
        sa.ForeignKeyConstraint(
            ["principal_user_id", "tenant_id"],
            ["users.id", "users.org_id"],
            name="fk_effect_intent_actor_tenant",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["agent_goal_run_id", "tenant_id", "principal_user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            name="fk_effect_intent_goal_principal",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            [
                "approval_decision_id",
                "tenant_id",
                "approval_checkpoint_id",
                "approval_decision_kind",
                "approval_reviewer_user_id",
                "approval_effect_digest",
                "approval_policy_epoch",
                "approval_authority_epoch",
                "approval_expires_at",
            ],
            [
                "approval_decision.decision_id",
                "approval_decision.tenant_id",
                "approval_decision.checkpoint_id",
                "approval_decision.decision",
                "approval_decision.decided_by_user_id",
                "approval_decision.effect_digest",
                "approval_decision.policy_epoch",
                "approval_decision.authority_epoch",
                "approval_decision.approval_expires_at",
            ],
            name="fk_effect_intent_exact_approval",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "actor_kind IN ('user','agent','service')", name="ck_effect_intent_actor_kind"
        ),
        sa.CheckConstraint(
            "(actor_kind = 'user' AND actor_id = principal_user_id AND agent_id IS NULL) OR (actor_kind = 'agent' AND actor_id = agent_id AND agent_id IS NOT NULL) OR (actor_kind = 'service' AND agent_id IS NULL)",
            name="ck_effect_intent_actor_shape",
        ),
        sa.CheckConstraint(
            "risk IN ('low','medium','high','critical')", name="ck_effect_intent_risk"
        ),
        sa.CheckConstraint(
            "reversibility IN ('reversible','compensatable','irreversible')",
            name="ck_effect_intent_reversibility",
        ),
        sa.CheckConstraint(
            "budget_microunits BETWEEN 0 AND 1000000000000000000", name="ck_effect_intent_budget"
        ),
        sa.CheckConstraint(
            "policy_epoch <> 'legacy-unversioned' AND authority_epoch <> 'legacy-unversioned'",
            name="ck_effect_intent_authority_epochs",
        ),
        sa.CheckConstraint(
            "(approval_required = false AND approval_checkpoint_id IS NULL AND approval_decision_id IS NULL AND approval_decision_kind IS NULL AND approval_reviewer_user_id IS NULL AND approval_effect_digest IS NULL AND approval_policy_epoch IS NULL AND approval_authority_epoch IS NULL AND approval_expires_at IS NULL) OR (approval_required = true AND approval_checkpoint_id IS NOT NULL AND approval_decision_id IS NOT NULL AND approval_decision_kind = 'approved' AND approval_reviewer_user_id IS NOT NULL AND approval_reviewer_user_id <> principal_user_id AND approval_effect_digest = intent_digest AND approval_policy_epoch = policy_epoch AND approval_authority_epoch = authority_epoch AND approval_expires_at IS NOT NULL AND approval_expires_at > created_at)",
            name="ck_effect_intent_approval_shape",
        ),
        sa.CheckConstraint(
            "risk NOT IN ('high','critical') OR approval_required = true",
            name="ck_effect_intent_high_risk_approval",
        ),
        sa.CheckConstraint(
            "reversibility <> 'irreversible' OR approval_required = true",
            name="ck_effect_intent_irreversible_approval",
        ),
        sa.CheckConstraint(
            f"arguments_digest ~ '{_SHA256}'", name="ck_effect_intent_arguments_digest"
        ),
        sa.CheckConstraint(
            f"preconditions_digest ~ '{_SHA256}'", name="ck_effect_intent_preconditions_digest"
        ),
        sa.CheckConstraint(
            f"postconditions_digest ~ '{_SHA256}'", name="ck_effect_intent_postconditions_digest"
        ),
        sa.CheckConstraint(f"intent_digest ~ '{_SHA256}'", name="ck_effect_intent_digest"),
        sa.CheckConstraint(
            f"approval_effect_digest IS NULL OR approval_effect_digest ~ '{_SHA256}'",
            name="ck_effect_intent_approval_digest",
        ),
        sa.CheckConstraint("max_attempts BETWEEN 1 AND 101", name="ck_effect_intent_max_attempts"),
    )
    op.create_index(
        "ix_effect_intent_tenant_actor_created",
        "effect_intents",
        ["tenant_id", "actor_id", "created_at"],
    )
    op.create_index(
        "ix_effect_intent_tenant_goal", "effect_intents", ["tenant_id", "agent_goal_run_id"]
    )
    op.create_index(
        "ix_effect_intent_tenant_kind_created",
        "effect_intents",
        ["tenant_id", "effect_kind", "created_at"],
    )

    op.create_table(
        "effect_attempts",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("intent_id", sa.String(64), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("compensation_id", sa.String(64), nullable=True),
        sa.Column("operation_kind", sa.String(16), nullable=False),
        sa.Column("attempt_number", sa.SmallInteger(), nullable=False),
        sa.Column("claim_version", sa.Integer(), nullable=False),
        sa.Column("state", sa.String(24), nullable=False),
        sa.Column("lease_owner", sa.String(128), nullable=False),
        sa.Column("lease_token", sa.String(64), nullable=False),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("kill_switch_version", sa.Integer(), nullable=False),
        sa.Column("authority_checked_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("dispatch_started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("terminal_receipt_id", sa.String(64), nullable=True),
        sa.Column("terminal_receipt_kind", sa.String(32), nullable=True),
        sa.Column("terminal_outcome", sa.String(24), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint(
            "id", "tenant_id", "intent_id", name="uq_effect_attempt_tenant_identity"
        ),
        sa.ForeignKeyConstraint(
            ["intent_id", "tenant_id"],
            ["effect_intents.id", "effect_intents.tenant_id"],
            name="fk_effect_attempt_intent_tenant",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "operation_kind IN ('forward','compensation')", name="ck_effect_attempt_operation_kind"
        ),
        sa.CheckConstraint(
            "(operation_kind = 'forward' AND compensation_id IS NULL) OR (operation_kind = 'compensation' AND compensation_id IS NOT NULL)",
            name="ck_effect_attempt_operation_shape",
        ),
        sa.CheckConstraint(
            "state IN ('claimed','dispatching','unknown','closed')", name="ck_effect_attempt_state"
        ),
        sa.CheckConstraint(
            "attempt_number BETWEEN 1 AND 101 AND claim_version >= 1 AND kill_switch_version >= 0",
            name="ck_effect_attempt_counters",
        ),
        sa.CheckConstraint(
            "state NOT IN ('dispatching','unknown','closed') OR dispatch_started_at IS NOT NULL",
            name="ck_effect_attempt_dispatch_watermark",
        ),
        sa.CheckConstraint(
            "(state = 'closed' AND terminal_receipt_id IS NOT NULL AND terminal_receipt_kind IS NOT NULL AND terminal_outcome IS NOT NULL AND closed_at IS NOT NULL) OR (state <> 'closed' AND terminal_receipt_id IS NULL AND terminal_receipt_kind IS NULL AND terminal_outcome IS NULL AND closed_at IS NULL)",
            name="ck_effect_attempt_terminal_shape",
        ),
        sa.CheckConstraint(
            "lease_expires_at > started_at AND heartbeat_at >= started_at AND authority_checked_at >= started_at AND updated_at >= started_at",
            name="ck_effect_attempt_time_order",
        ),
    )
    op.create_index(
        "ux_effect_attempt_forward_number",
        "effect_attempts",
        ["intent_id", "attempt_number"],
        unique=True,
        postgresql_where=sa.text("compensation_id IS NULL"),
    )
    op.create_index(
        "ux_effect_attempt_compensation_number",
        "effect_attempts",
        ["compensation_id", "attempt_number"],
        unique=True,
        postgresql_where=sa.text("compensation_id IS NOT NULL"),
    )
    op.create_index(
        "ix_effect_attempt_tenant_recovery",
        "effect_attempts",
        ["tenant_id", "state", "lease_expires_at"],
    )
    op.create_index(
        "ix_effect_attempt_tenant_intent_started",
        "effect_attempts",
        ["tenant_id", "intent_id", "started_at"],
    )

    op.create_table(
        "effect_receipts",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("attempt_id", sa.String(64), nullable=False),
        sa.Column("intent_id", sa.String(64), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("receipt_kind", sa.String(32), nullable=False),
        sa.Column("outcome", sa.String(24), nullable=False),
        sa.Column("adapter_name", sa.String(128), nullable=False),
        sa.Column("adapter_version", sa.String(64), nullable=False),
        sa.Column("provider_operation_ref", sa.String(256), nullable=True),
        sa.Column("provider_receipt_digest", sa.String(64), nullable=True),
        sa.Column("evidence_digest", sa.String(64), nullable=False),
        sa.Column("verifier_name", sa.String(128), nullable=True),
        sa.Column("verifier_version", sa.String(64), nullable=True),
        sa.Column("verifier_policy_version", sa.String(128), nullable=True),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["attempt_id", "tenant_id", "intent_id"],
            ["effect_attempts.id", "effect_attempts.tenant_id", "effect_attempts.intent_id"],
            name="fk_effect_receipt_attempt_tenant",
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint(
            "id", "tenant_id", "intent_id", name="uq_effect_receipt_tenant_identity"
        ),
        sa.UniqueConstraint(
            "id",
            "attempt_id",
            "tenant_id",
            "intent_id",
            "receipt_kind",
            "outcome",
            name="uq_effect_receipt_terminal_identity",
        ),
        sa.UniqueConstraint(
            "attempt_id", "receipt_kind", "evidence_digest", name="uq_effect_receipt_evidence"
        ),
        sa.CheckConstraint(
            "receipt_kind IN ('dispatch_result','reconciliation','postcondition')",
            name="ck_effect_receipt_kind",
        ),
        sa.CheckConstraint(
            "(receipt_kind IN ('dispatch_result','reconciliation') AND outcome IN ('applied','not_applied','unknown')) OR (receipt_kind = 'postcondition' AND outcome IN ('verified','rejected','inconclusive'))",
            name="ck_effect_receipt_kind_outcome",
        ),
        sa.CheckConstraint(
            "(receipt_kind = 'postcondition' AND verifier_name IS NOT NULL AND verifier_version IS NOT NULL AND verifier_policy_version IS NOT NULL) OR (receipt_kind <> 'postcondition' AND verifier_name IS NULL AND verifier_version IS NULL AND verifier_policy_version IS NULL)",
            name="ck_effect_receipt_verifier_shape",
        ),
        sa.CheckConstraint(
            f"evidence_digest ~ '{_SHA256}'", name="ck_effect_receipt_evidence_digest"
        ),
        sa.CheckConstraint(
            f"provider_receipt_digest IS NULL OR provider_receipt_digest ~ '{_SHA256}'",
            name="ck_effect_receipt_provider_digest",
        ),
    )
    op.create_index(
        "ux_effect_receipt_provider_operation",
        "effect_receipts",
        ["tenant_id", "adapter_name", "provider_operation_ref"],
        unique=True,
        postgresql_where=sa.text("provider_operation_ref IS NOT NULL"),
    )
    op.create_index(
        "ux_effect_receipt_verified_postcondition",
        "effect_receipts",
        ["intent_id"],
        unique=True,
        postgresql_where=sa.text("receipt_kind = 'postcondition' AND outcome = 'verified'"),
    )
    op.create_index(
        "ix_effect_receipt_tenant_intent_observed",
        "effect_receipts",
        ["tenant_id", "intent_id", "observed_at"],
    )
    op.create_index(
        "ix_effect_receipt_tenant_attempt_kind",
        "effect_receipts",
        ["tenant_id", "attempt_id", "receipt_kind"],
    )

    op.create_table(
        "effect_compensations",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("intent_id", sa.String(64), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column(
            "intent_reversibility", sa.String(24), nullable=False, server_default="compensatable"
        ),
        sa.Column("effect_kind", sa.String(64), nullable=False),
        sa.Column("schema_id", sa.String(128), nullable=False),
        sa.Column("schema_version", sa.String(64), nullable=False),
        sa.Column("arguments_ref", sa.String(256), nullable=False),
        sa.Column("arguments_digest", sa.String(64), nullable=False),
        sa.Column("preconditions_ref", sa.String(256), nullable=False),
        sa.Column("preconditions_digest", sa.String(64), nullable=False),
        sa.Column("postconditions_ref", sa.String(256), nullable=False),
        sa.Column("postconditions_digest", sa.String(64), nullable=False),
        sa.Column("idempotency_key", sa.String(128), nullable=False),
        sa.Column("compensation_digest", sa.String(64), nullable=False),
        sa.Column("max_attempts", sa.SmallInteger(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "id", "tenant_id", "intent_id", name="uq_effect_compensation_tenant_identity"
        ),
        sa.UniqueConstraint(
            "tenant_id", "intent_id", "idempotency_key", name="uq_effect_compensation_idempotency"
        ),
        sa.ForeignKeyConstraint(
            ["intent_id", "tenant_id", "intent_reversibility"],
            ["effect_intents.id", "effect_intents.tenant_id", "effect_intents.reversibility"],
            name="fk_effect_compensation_intent_tenant",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "intent_reversibility = 'compensatable'", name="ck_effect_compensation_reversibility"
        ),
        sa.CheckConstraint(
            "max_attempts BETWEEN 1 AND 101", name="ck_effect_compensation_max_attempts"
        ),
        sa.CheckConstraint(
            f"arguments_digest ~ '{_SHA256}'", name="ck_effect_compensation_arguments_digest"
        ),
        sa.CheckConstraint(
            f"preconditions_digest ~ '{_SHA256}'",
            name="ck_effect_compensation_preconditions_digest",
        ),
        sa.CheckConstraint(
            f"postconditions_digest ~ '{_SHA256}'",
            name="ck_effect_compensation_postconditions_digest",
        ),
        sa.CheckConstraint(
            f"compensation_digest ~ '{_SHA256}'", name="ck_effect_compensation_digest"
        ),
    )
    op.create_index(
        "ix_effect_compensation_tenant_intent_created",
        "effect_compensations",
        ["tenant_id", "intent_id", "created_at"],
    )

    op.create_foreign_key(
        "fk_effect_attempt_compensation_tenant",
        "effect_attempts",
        "effect_compensations",
        ["compensation_id", "tenant_id", "intent_id"],
        ["id", "tenant_id", "intent_id"],
        ondelete="RESTRICT",
    )
    op.create_foreign_key(
        "fk_effect_attempt_terminal_receipt",
        "effect_attempts",
        "effect_receipts",
        [
            "terminal_receipt_id",
            "id",
            "tenant_id",
            "intent_id",
            "terminal_receipt_kind",
            "terminal_outcome",
        ],
        ["id", "attempt_id", "tenant_id", "intent_id", "receipt_kind", "outcome"],
        ondelete="RESTRICT",
    )
    for table in ("effect_intents", "effect_receipts", "effect_compensations"):
        _immutable_trigger(table)
    op.execute(
        sa.text("""
        CREATE FUNCTION guard_effect_attempt_mutation() RETURNS trigger AS $$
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
        CREATE TRIGGER trg_effect_attempt_guard
        BEFORE UPDATE OR DELETE ON effect_attempts
        FOR EACH ROW EXECUTE FUNCTION guard_effect_attempt_mutation();
    """)
    )


def downgrade() -> None:
    bind = op.get_bind()
    retained = int(
        bind.execute(
            sa.text(
                "SELECT (SELECT count(*) FROM effect_intents) + "
                "(SELECT count(*) FROM effect_attempts) + "
                "(SELECT count(*) FROM effect_receipts) + "
                "(SELECT count(*) FROM effect_compensations)"
            )
        ).scalar_one()
    )
    if retained:
        raise RuntimeError("0077 downgrade refused: retained effect evidence must not be discarded")
    authority_evidence = int(
        bind.execute(
            sa.text(
                "SELECT (SELECT count(*) FROM loop_checkpoint "
                "WHERE authority_epoch IS NOT NULL OR approval_expires_at IS NOT NULL) + "
                "(SELECT count(*) FROM approval_decision "
                "WHERE authority_epoch IS NOT NULL OR approval_expires_at IS NOT NULL)"
            )
        ).scalar_one()
    )
    if authority_evidence:
        raise RuntimeError(
            "0077 downgrade refused: bound approval authority evidence must not be discarded"
        )
    op.execute(
        sa.text(
            "DROP TRIGGER IF EXISTS trg_effect_attempt_guard ON effect_attempts; DROP FUNCTION IF EXISTS guard_effect_attempt_mutation();"
        )
    )
    for table in ("effect_compensations", "effect_receipts", "effect_intents"):
        op.execute(
            sa.text(
                f"DROP TRIGGER IF EXISTS trg_{table}_immutable ON {table}; DROP FUNCTION IF EXISTS reject_{table}_mutation();"
            )
        )
    op.drop_constraint("fk_effect_attempt_terminal_receipt", "effect_attempts", type_="foreignkey")
    op.drop_constraint(
        "fk_effect_attempt_compensation_tenant", "effect_attempts", type_="foreignkey"
    )
    op.drop_table("effect_compensations")
    op.drop_table("effect_receipts")
    op.drop_table("effect_attempts")
    op.drop_table("effect_intents")
    op.drop_constraint("uq_approval_decision_effect_authority", "approval_decision", type_="unique")
    op.drop_constraint("ck_approval_decision_effect_binding", "approval_decision", type_="check")
    op.create_check_constraint(
        "ck_approval_decision_effect_binding",
        "approval_decision",
        "(effect_digest IS NULL AND policy_epoch IS NULL) OR "
        "(length(effect_digest) = 64 AND policy_epoch IS NOT NULL)",
    )
    op.drop_column("approval_decision", "approval_expires_at")
    op.drop_column("approval_decision", "authority_epoch")
    op.drop_column("loop_checkpoint", "approval_expires_at")
    op.drop_column("loop_checkpoint", "authority_epoch")
