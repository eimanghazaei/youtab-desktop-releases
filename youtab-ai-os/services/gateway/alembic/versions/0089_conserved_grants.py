"""Recursive-delegation lineage and conserved grants on agent goal runs.

Revision ID: 0089_conserved_grants
Revises: 0088_shared_durable_enforcement

Adds the parent/child lineage and settlement columns WP-10 deferred, so a child
goal-run's budget is a share carved from its parent's remaining grant rather than
a fresh full allowance (ADR-0045).  Purely additive to ``agent_goal_runs``: three
nullable-or-defaulted columns, a widened state domain that admits the honest
terminal ``orphaned``, well-founded lineage constraints, and a self-referential
foreign key so a child can never name a parent in another tenant.
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0089_conserved_grants"
down_revision = "0088_shared_durable_enforcement"
branch_labels = None
depends_on = None


# The WP-10 domains, verbatim, so the downgrade restores exactly what it widened.
_STATE_BASE = (
    "'queued','running','awaiting_approval','blocked','succeeded','failed','cancelled','expired'"
)
_STATE_WIDE = _STATE_BASE + ",'orphaned'"
_TERMINAL_BASE = "'succeeded','failed','cancelled','expired'"
_TERMINAL_WIDE = _TERMINAL_BASE + ",'orphaned'"


def upgrade() -> None:
    op.add_column("agent_goal_runs", sa.Column("parent_run_id", sa.String(64), nullable=True))
    op.add_column(
        "agent_goal_runs",
        sa.Column("spawn_depth", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "agent_goal_runs",
        sa.Column("grant_settled", sa.Boolean(), nullable=False, server_default=sa.text("false")),
    )

    # Widen the state domain and the terminal-time equivalence to admit
    # ``orphaned`` — a child severed from the authority that funded it.
    op.drop_constraint("ck_agent_goal_run_state", "agent_goal_runs", type_="check")
    op.create_check_constraint(
        "ck_agent_goal_run_state", "agent_goal_runs", f"state IN ({_STATE_WIDE})"
    )
    op.drop_constraint("ck_agent_goal_run_terminal_time", "agent_goal_runs", type_="check")
    op.create_check_constraint(
        "ck_agent_goal_run_terminal_time",
        "agent_goal_runs",
        f"(state IN ({_TERMINAL_WIDE})) = (terminal_at IS NOT NULL)",
    )

    # Well-founded lineage: a root funds itself (no parent, depth 0); a child names
    # its funder and sits strictly deeper.  ``spawn_depth`` is an ordering, not a cap.
    op.create_check_constraint(
        "ck_agent_goal_run_lineage",
        "agent_goal_runs",
        "(parent_run_id IS NULL AND spawn_depth = 0) OR "
        "(parent_run_id IS NOT NULL AND spawn_depth >= 1)",
    )
    op.create_check_constraint(
        "ck_agent_goal_run_not_self_parent",
        "agent_goal_runs",
        "parent_run_id IS NULL OR parent_run_id <> id",
    )
    op.create_check_constraint(
        "ck_agent_goal_run_grant_settled_terminal",
        "agent_goal_runs",
        f"grant_settled = false OR state IN ({_TERMINAL_WIDE})",
    )

    # A child's parent is another run of the same principal.  RESTRICT: an
    # accounted parent may not be deleted out from under the children it funds.
    op.create_foreign_key(
        "fk_agent_goal_run_parent_identity",
        "agent_goal_runs",
        "agent_goal_runs",
        ["parent_run_id", "tenant_id", "user_id"],
        ["id", "tenant_id", "user_id"],
        ondelete="RESTRICT",
    )
    op.create_index(
        "ix_agent_goal_run_parent",
        "agent_goal_runs",
        ["tenant_id", "user_id", "parent_run_id"],
    )


def downgrade() -> None:
    bind = op.get_bind()
    # The lineage columns carry conserved-grant accounting: which runs funded
    # which, and which orphans still owe a settlement.  Dropping them under live
    # delegation would erase that record and could strand a reserved share, so the
    # downgrade refuses rather than destroy it — mirroring WP-10's 0072/0073.
    outstanding = int(
        bind.execute(
            sa.text(
                "SELECT count(*) FROM agent_goal_runs "
                "WHERE parent_run_id IS NOT NULL OR state = 'orphaned'"
            )
        ).scalar_one()
    )
    if outstanding:
        raise RuntimeError(
            "0078 downgrade refused: recursive delegation lineage exists; settle or "
            "reap child runs before removing the conserved-grant columns"
        )

    op.drop_index("ix_agent_goal_run_parent", table_name="agent_goal_runs")
    op.drop_constraint("fk_agent_goal_run_parent_identity", "agent_goal_runs", type_="foreignkey")
    op.drop_constraint("ck_agent_goal_run_grant_settled_terminal", "agent_goal_runs", type_="check")
    op.drop_constraint("ck_agent_goal_run_not_self_parent", "agent_goal_runs", type_="check")
    op.drop_constraint("ck_agent_goal_run_lineage", "agent_goal_runs", type_="check")

    # Restore the exact WP-10 domains.  Safe because the guard above proved no
    # ``orphaned`` row remains that the narrowed constraint would reject.
    op.drop_constraint("ck_agent_goal_run_terminal_time", "agent_goal_runs", type_="check")
    op.create_check_constraint(
        "ck_agent_goal_run_terminal_time",
        "agent_goal_runs",
        f"(state IN ({_TERMINAL_BASE})) = (terminal_at IS NOT NULL)",
    )
    op.drop_constraint("ck_agent_goal_run_state", "agent_goal_runs", type_="check")
    op.create_check_constraint(
        "ck_agent_goal_run_state", "agent_goal_runs", f"state IN ({_STATE_BASE})"
    )

    op.drop_column("agent_goal_runs", "grant_settled")
    op.drop_column("agent_goal_runs", "spawn_depth")
    op.drop_column("agent_goal_runs", "parent_run_id")
