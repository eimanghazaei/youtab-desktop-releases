"""Bind approvals to immutable effect and policy identities.

Revision ID: 0073_bound_effect_approvals
Revises: 0072_durable_agent_goal_runs
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0073_bound_effect_approvals"
down_revision = "0072_durable_agent_goal_runs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("loop_checkpoint", sa.Column("effect_digest", sa.String(64), nullable=True))
    op.add_column("loop_checkpoint", sa.Column("policy_epoch", sa.String(128), nullable=True))
    op.add_column("loop_checkpoint", sa.Column("actor_user_id", sa.String(64), nullable=True))
    op.add_column("approval_decision", sa.Column("effect_digest", sa.String(64), nullable=True))
    op.add_column("approval_decision", sa.Column("policy_epoch", sa.String(128), nullable=True))
    op.add_column(
        "approval_decision", sa.Column("decided_by_user_id", sa.String(64), nullable=True)
    )
    bind = op.get_bind()
    mismatched_tenants = int(
        bind.execute(
            sa.text(
                "SELECT count(*) FROM approval_decision ad "
                "JOIN loop_checkpoint cp ON cp.checkpoint_id = ad.checkpoint_id "
                "WHERE ad.tenant_id <> cp.tenant_id"
            )
        ).scalar_one()
    )
    duplicate_terminals = int(
        bind.execute(
            sa.text(
                "SELECT count(*) FROM ("
                "SELECT checkpoint_id FROM approval_decision "
                "WHERE decision IN ('approved','rejected','expired') "
                "GROUP BY checkpoint_id HAVING count(*) > 1"
                ") conflicts"
            )
        ).scalar_one()
    )
    if mismatched_tenants or duplicate_terminals:
        raise RuntimeError(
            "0073 upgrade refused: repair legacy cross-tenant approvals or "
            "multiple terminal decisions before installing effect authority guards"
        )
    op.create_check_constraint(
        "ck_loop_checkpoint_effect_binding",
        "loop_checkpoint",
        "(effect_digest IS NULL AND policy_epoch IS NULL) OR "
        "(length(effect_digest) = 64 AND policy_epoch IS NOT NULL)",
    )
    op.create_unique_constraint(
        "uq_loop_checkpoint_tenant_identity",
        "loop_checkpoint",
        ["checkpoint_id", "tenant_id"],
    )
    op.drop_constraint(
        "approval_decision_checkpoint_id_fkey", "approval_decision", type_="foreignkey"
    )
    op.create_foreign_key(
        "fk_approval_decision_checkpoint_tenant",
        "approval_decision",
        "loop_checkpoint",
        ["checkpoint_id", "tenant_id"],
        ["checkpoint_id", "tenant_id"],
        ondelete="RESTRICT",
    )
    op.create_index(
        "ux_approval_decision_one_terminal_per_checkpoint",
        "approval_decision",
        ["checkpoint_id"],
        unique=True,
        postgresql_where=sa.text("decision IN ('approved','rejected','expired')"),
    )
    op.create_check_constraint(
        "ck_approval_decision_effect_binding",
        "approval_decision",
        "(effect_digest IS NULL AND policy_epoch IS NULL) OR "
        "(length(effect_digest) = 64 AND policy_epoch IS NOT NULL)",
    )


def downgrade() -> None:
    bind = op.get_bind()
    bound = int(
        bind.execute(
            sa.text(
                "SELECT (SELECT count(*) FROM loop_checkpoint WHERE effect_digest IS NOT NULL) + "
                "(SELECT count(*) FROM approval_decision WHERE effect_digest IS NOT NULL)"
            )
        ).scalar_one()
    )
    if bound:
        raise RuntimeError("0073 downgrade refused: bound approval evidence must not be discarded")
    op.drop_index(
        "ux_approval_decision_one_terminal_per_checkpoint",
        table_name="approval_decision",
    )
    op.drop_constraint(
        "fk_approval_decision_checkpoint_tenant",
        "approval_decision",
        type_="foreignkey",
    )
    op.create_foreign_key(
        "approval_decision_checkpoint_id_fkey",
        "approval_decision",
        "loop_checkpoint",
        ["checkpoint_id"],
        ["checkpoint_id"],
    )
    op.drop_constraint("uq_loop_checkpoint_tenant_identity", "loop_checkpoint", type_="unique")
    op.drop_constraint("ck_approval_decision_effect_binding", "approval_decision", type_="check")
    op.drop_constraint("ck_loop_checkpoint_effect_binding", "loop_checkpoint", type_="check")
    op.drop_column("approval_decision", "decided_by_user_id")
    op.drop_column("approval_decision", "policy_epoch")
    op.drop_column("approval_decision", "effect_digest")
    op.drop_column("loop_checkpoint", "actor_user_id")
    op.drop_column("loop_checkpoint", "policy_epoch")
    op.drop_column("loop_checkpoint", "effect_digest")
