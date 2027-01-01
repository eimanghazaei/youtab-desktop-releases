"""Add durable, verifier-gated agent goal execution journals.

Revision ID: 0072_durable_agent_goal_runs
Revises: 0071_youtab_chat_ep0_flag
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0072_durable_agent_goal_runs"
down_revision = "0071_youtab_chat_ep0_flag"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_goal_runs",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("goal_id", sa.String(128), nullable=False),
        sa.Column("agent_id", sa.String(128), nullable=False),
        sa.Column("delegation_lease_id", sa.String(128), nullable=False),
        sa.Column("delegation_issued_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("delegation_expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("authority_epoch", sa.Integer(), nullable=False),
        sa.Column("verifier_name", sa.String(128), nullable=False),
        sa.Column("verifier_version", sa.String(128), nullable=False),
        sa.Column("verifier_policy_version", sa.String(128), nullable=False),
        sa.Column("idempotency_key", sa.String(128), nullable=False),
        sa.Column("goal_digest", sa.String(64), nullable=False),
        sa.Column("state", sa.String(24), nullable=False, server_default="queued"),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("max_attempts", sa.SmallInteger(), nullable=False),
        sa.Column("max_iterations", sa.Integer(), nullable=False),
        sa.Column("max_elapsed_seconds", sa.Integer(), nullable=False),
        sa.Column("max_cost_microunits", sa.BigInteger(), nullable=False),
        sa.Column("max_input_tokens", sa.BigInteger(), nullable=False),
        sa.Column("max_output_tokens", sa.BigInteger(), nullable=False),
        sa.Column("attempts_started", sa.SmallInteger(), nullable=False, server_default="0"),
        sa.Column("iterations_completed", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cost_microunits", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("input_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("lease_owner", sa.String(128)),
        sa.Column("lease_token", sa.String(64)),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True)),
        sa.Column("cancel_requested_at", sa.DateTime(timezone=True)),
        sa.Column("cancel_requested_by_user_id", sa.String(64)),
        sa.Column("blocked_reason_code", sa.String(48)),
        sa.Column("failure_code", sa.String(48)),
        sa.Column("verified_marker", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("verifier_receipt_id", sa.String(128)),
        sa.Column("verifier_receipt_digest", sa.String(64)),
        sa.Column("verified_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("terminal_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint(
            "tenant_id",
            "user_id",
            "idempotency_key",
            name="uq_agent_goal_run_principal_idempotency",
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "user_id",
            "delegation_lease_id",
            name="uq_agent_goal_run_principal_lease",
        ),
        sa.UniqueConstraint("id", "tenant_id", "user_id", name="uq_agent_goal_run_identity"),
        sa.CheckConstraint(
            "state IN ('queued','running','awaiting_approval','blocked','succeeded','failed','cancelled','expired')",
            name="ck_agent_goal_run_state",
        ),
        sa.CheckConstraint(
            "max_attempts BETWEEN 1 AND 101 AND max_iterations BETWEEN 1 AND 10000 AND max_elapsed_seconds BETWEEN 1 AND 31536000 AND max_cost_microunits BETWEEN 0 AND 1000000000000000000 AND max_input_tokens BETWEEN 1 AND 1000000000000 AND max_output_tokens BETWEEN 1 AND 1000000000000",
            name="ck_agent_goal_run_bounds",
        ),
        sa.CheckConstraint(
            "attempts_started BETWEEN 0 AND max_attempts AND iterations_completed BETWEEN 0 AND max_iterations AND cost_microunits BETWEEN 0 AND max_cost_microunits AND input_tokens BETWEEN 0 AND max_input_tokens AND output_tokens BETWEEN 0 AND max_output_tokens",
            name="ck_agent_goal_run_counters",
        ),
        sa.CheckConstraint("version >= 1", name="ck_agent_goal_run_version"),
        sa.CheckConstraint("authority_epoch >= 1", name="ck_agent_goal_run_authority_epoch"),
        sa.CheckConstraint(
            "delegation_expires_at > delegation_issued_at",
            name="ck_agent_goal_run_delegation_window",
        ),
        sa.CheckConstraint(
            "((state = 'running') AND lease_owner IS NOT NULL AND lease_token IS NOT NULL AND lease_expires_at IS NOT NULL AND heartbeat_at IS NOT NULL) OR ((state <> 'running') AND lease_owner IS NULL AND lease_token IS NULL AND lease_expires_at IS NULL AND heartbeat_at IS NULL)",
            name="ck_agent_goal_run_lease_shape",
        ),
        sa.CheckConstraint(
            "(state IN ('succeeded','failed','cancelled','expired')) = (terminal_at IS NOT NULL)",
            name="ck_agent_goal_run_terminal_time",
        ),
        sa.CheckConstraint(
            "state <> 'succeeded' OR (verified_marker = true AND verifier_receipt_id IS NOT NULL AND verifier_receipt_digest IS NOT NULL AND verified_at IS NOT NULL)",
            name="ck_agent_goal_run_verified_success",
        ),
        sa.CheckConstraint(
            "state <> 'cancelled' OR cancel_requested_at IS NOT NULL",
            name="ck_agent_goal_run_cancelled_was_requested",
        ),
    )
    op.create_index(
        "ix_agent_goal_run_tenant_user_state", "agent_goal_runs", ["tenant_id", "user_id", "state"]
    )
    op.create_index(
        "ix_agent_goal_run_expired_lease", "agent_goal_runs", ["state", "lease_expires_at"]
    )

    op.create_table(
        "agent_goal_attempts",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("attempt_number", sa.SmallInteger(), nullable=False),
        sa.Column("claim_version", sa.Integer(), nullable=False),
        sa.Column("lease_owner", sa.String(128), nullable=False),
        sa.Column("lease_token", sa.String(64), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            ondelete="RESTRICT",
            name="fk_agent_goal_attempt_run_identity",
        ),
        sa.UniqueConstraint("run_id", "attempt_number", name="uq_agent_goal_attempt_number"),
        sa.UniqueConstraint("run_id", "lease_token", name="uq_agent_goal_attempt_lease_token"),
        sa.CheckConstraint("attempt_number >= 1", name="ck_agent_goal_attempt_number"),
        sa.CheckConstraint("claim_version >= 2", name="ck_agent_goal_attempt_claim_version"),
    )
    op.create_index(
        "ix_agent_goal_attempt_tenant_run", "agent_goal_attempts", ["tenant_id", "run_id"]
    )

    op.create_table(
        "agent_goal_checkpoints",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("attempt_number", sa.SmallInteger(), nullable=False),
        sa.Column("iteration_number", sa.Integer(), nullable=False),
        sa.Column("checkpoint_kind", sa.String(32), nullable=False),
        sa.Column("checkpoint_digest", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            ondelete="RESTRICT",
            name="fk_agent_goal_checkpoint_run_identity",
        ),
        sa.UniqueConstraint(
            "run_id", "iteration_number", name="uq_agent_goal_checkpoint_iteration"
        ),
        sa.CheckConstraint(
            "attempt_number >= 1 AND iteration_number >= 1", name="ck_agent_goal_checkpoint_numbers"
        ),
    )
    op.create_index(
        "ix_agent_goal_checkpoint_tenant_run", "agent_goal_checkpoints", ["tenant_id", "run_id"]
    )

    op.create_table(
        "agent_goal_evidence",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("attempt_number", sa.SmallInteger()),
        sa.Column("source_evidence_id", sa.String(128)),
        sa.Column("evidence_kind", sa.String(32), nullable=False),
        sa.Column("evidence_digest", sa.String(64), nullable=False),
        sa.Column("verifier_name", sa.String(128)),
        sa.Column("verifier_version", sa.String(128)),
        sa.Column("policy_version", sa.String(128)),
        sa.Column("verdict", sa.String(16)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id", "tenant_id", "user_id"],
            ["agent_goal_runs.id", "agent_goal_runs.tenant_id", "agent_goal_runs.user_id"],
            ondelete="RESTRICT",
            name="fk_agent_goal_evidence_run_identity",
        ),
        sa.UniqueConstraint(
            "run_id", "evidence_kind", "evidence_digest", name="uq_agent_goal_evidence_digest"
        ),
        sa.UniqueConstraint(
            "run_id", "source_evidence_id", name="uq_agent_goal_evidence_source_id"
        ),
        sa.UniqueConstraint(
            "id",
            "run_id",
            "tenant_id",
            "user_id",
            "verifier_name",
            "verifier_version",
            "policy_version",
            name="uq_agent_goal_evidence_receipt_identity",
        ),
        sa.CheckConstraint(
            "attempt_number IS NULL OR attempt_number >= 1", name="ck_agent_goal_evidence_attempt"
        ),
        sa.CheckConstraint(
            "verdict IS NULL OR verdict IN ('verified','rejected','inconclusive')",
            name="ck_agent_goal_evidence_verdict",
        ),
        sa.CheckConstraint(
            "evidence_kind <> 'verifier_receipt' OR (verdict = 'verified' AND verifier_name IS NOT NULL AND verifier_version IS NOT NULL AND policy_version IS NOT NULL)",
            name="ck_agent_goal_evidence_verified_receipt",
        ),
    )
    op.create_index(
        "ix_agent_goal_evidence_tenant_run", "agent_goal_evidence", ["tenant_id", "run_id"]
    )
    op.create_foreign_key(
        "fk_agent_goal_run_verified_receipt",
        "agent_goal_runs",
        "agent_goal_evidence",
        [
            "verifier_receipt_id",
            "id",
            "tenant_id",
            "user_id",
            "verifier_name",
            "verifier_version",
            "verifier_policy_version",
        ],
        [
            "id",
            "run_id",
            "tenant_id",
            "user_id",
            "verifier_name",
            "verifier_version",
            "policy_version",
        ],
        ondelete="RESTRICT",
    )


def downgrade() -> None:
    bind = op.get_bind()
    retained = sum(
        int(
            bind.execute(sa.text(f"SELECT COUNT(*) FROM {table}")).scalar_one()  # noqa: S608
        )
        for table in (
            "agent_goal_runs",
            "agent_goal_attempts",
            "agent_goal_checkpoints",
            "agent_goal_evidence",
        )
    )
    if retained:
        raise RuntimeError(
            "0072 downgrade refused: archive or explicitly drain durable Agent goal "
            "run evidence before removing its schema"
        )
    op.drop_constraint("fk_agent_goal_run_verified_receipt", "agent_goal_runs", type_="foreignkey")
    op.drop_index("ix_agent_goal_evidence_tenant_run", table_name="agent_goal_evidence")
    op.drop_table("agent_goal_evidence")
    op.drop_index("ix_agent_goal_checkpoint_tenant_run", table_name="agent_goal_checkpoints")
    op.drop_table("agent_goal_checkpoints")
    op.drop_index("ix_agent_goal_attempt_tenant_run", table_name="agent_goal_attempts")
    op.drop_table("agent_goal_attempts")
    op.drop_index("ix_agent_goal_run_expired_lease", table_name="agent_goal_runs")
    op.drop_index("ix_agent_goal_run_tenant_user_state", table_name="agent_goal_runs")
    op.drop_table("agent_goal_runs")
