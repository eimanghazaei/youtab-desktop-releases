"""Cognitive Ledger: drop the retired ``agent_replay_log`` table.

Revision ID: 0102_drop_agent_replay_log
Revises: 0101_brain_agent_run_event

By this revision every caller writes and reads ``brain_agent_run_event``
(the Ledger-owned table created and backfilled by 0101), and
``app.agents.replay`` / ``AgentReplayEntry`` have been removed from the code.
This drops the now-unused legacy table.

Fail-closed upgrade: the drop refuses if any ``agent_replay_log`` row is not
already present in ``brain_agent_run_event`` — evidence is never destroyed by a
migration, only by an explicit operator action. In a normal chain 0101 already
copied every row, so the guard passes.

Data-preserving downgrade: recreates ``agent_replay_log`` and copies every
event back from ``brain_agent_run_event`` (its superset), so a rollback
restores the legacy table with no loss.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0102_drop_agent_replay_log"
down_revision = "0101_brain_agent_run_event"
branch_labels = None
depends_on = None


def _table_exists(bind, name: str) -> bool:
    return sa.inspect(bind).has_table(name)


def upgrade() -> None:
    bind = op.get_bind()
    if not _table_exists(bind, "agent_replay_log"):
        return  # already absent (fresh bootstrap that only ran head migrations)

    if not _table_exists(bind, "brain_agent_run_event"):
        raise RuntimeError(
            "refusing to drop agent_replay_log: brain_agent_run_event is absent, so "
            "0101 has not converged the data. Run 0101 first."
        )

    # Fail closed: never drop a row that was not carried into the Ledger table.
    missing = bind.execute(
        sa.text(
            "SELECT COUNT(*) FROM agent_replay_log a "
            "WHERE NOT EXISTS ("
            "  SELECT 1 FROM brain_agent_run_event b "
            "  WHERE b.run_id = a.run_id AND b.step_idx = a.step_idx"
            ")"
        )
    ).scalar()
    if missing:
        raise RuntimeError(
            f"refusing to drop agent_replay_log: {missing} row(s) are not present in "
            "brain_agent_run_event. Re-run the 0101 backfill before dropping; a migration "
            "must not destroy run history."
        )

    op.drop_index("ix_agent_replay_run_step", table_name="agent_replay_log")
    op.drop_table("agent_replay_log")


def downgrade() -> None:
    bind = op.get_bind()
    if _table_exists(bind, "agent_replay_log"):
        return
    op.create_table(
        "agent_replay_log",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String, nullable=False),
        sa.Column("step_idx", sa.Integer, nullable=False),
        sa.Column("kind", sa.String, nullable=False),
        sa.Column("payload", sa.JSON, nullable=False),
        sa.Column(
            "occurred_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index(
        "ix_agent_replay_run_step", "agent_replay_log", ["run_id", "step_idx"], unique=True
    )
    # Restore the legacy table from the Ledger-owned superset (data-preserving).
    if _table_exists(bind, "brain_agent_run_event"):
        op.execute(
            sa.text(
                "INSERT INTO agent_replay_log (run_id, step_idx, kind, payload, occurred_at) "
                "SELECT run_id, step_idx, kind, payload, occurred_at FROM brain_agent_run_event"
            )
        )
