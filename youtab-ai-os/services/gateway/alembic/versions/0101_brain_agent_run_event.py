"""Cognitive Ledger: converge agent-run replay into a Ledger-owned table.

Revision ID: 0101_brain_agent_run_event
Revises: 0100_brain_ledger_anchor

Creates ``brain_agent_run_event`` — the Ledger's home for agent-run step
events — and **copies every existing ``agent_replay_log`` row into it**,
preserving the ``(run_id, step_idx)`` fence. Both tables coexist after this
revision (the shadow window): the retired ``app.agents.replay`` still reads
and writes ``agent_replay_log`` and the new ``app.brain.agent_run_ledger``
reads and writes ``brain_agent_run_event``, so the equivalence harness can
compare the two implementations side by side on one database. Revision 0102
drops ``agent_replay_log`` once callers have moved.

The schema is byte-for-byte the shape ``agent_replay_log`` carried, so the
backfill is a straight column copy, not a reshape. An append-only ``BEFORE
UPDATE`` trigger matches the discipline of the other Ledger tables.

Downgrade is data-preserving: any events written to the new table that are not
already in ``agent_replay_log`` are copied back before the new table is
dropped, so a rollback never destroys run history.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0101_brain_agent_run_event"
down_revision = "0100_brain_ledger_anchor"
branch_labels = None
depends_on = None


def _pg_guard() -> tuple[str, ...]:
    return (
        """
        CREATE OR REPLACE FUNCTION brain_agent_run_event_is_immutable()
        RETURNS TRIGGER AS $$
        BEGIN
            RAISE EXCEPTION USING ERRCODE='raise_exception',
                MESSAGE='brain_agent_run_event ' || OLD.run_id || '#' || OLD.step_idx
                    || ' is append-only; run events are immutable';
        END;
        $$ LANGUAGE plpgsql;
        """,
        """
        CREATE TRIGGER trg_brain_agent_run_event_is_immutable
        BEFORE UPDATE ON brain_agent_run_event
        FOR EACH ROW EXECUTE FUNCTION brain_agent_run_event_is_immutable();
        """,
    )


def _sqlite_guard() -> tuple[str, ...]:
    return (
        """
        CREATE TRIGGER trg_brain_agent_run_event_is_immutable
        BEFORE UPDATE ON brain_agent_run_event
        FOR EACH ROW
        BEGIN
            SELECT RAISE(ABORT, 'brain_agent_run_event is append-only; run events are immutable');
        END;
        """,
    )


def _guard(dialect: str) -> tuple[str, ...]:
    return (
        _pg_guard() if dialect == "postgresql" else _sqlite_guard() if dialect == "sqlite" else ()
    )


def _drop_guard(dialect: str) -> tuple[str, ...]:
    if dialect == "postgresql":
        return (
            "DROP TRIGGER IF EXISTS trg_brain_agent_run_event_is_immutable "
            "ON brain_agent_run_event",
            "DROP FUNCTION IF EXISTS brain_agent_run_event_is_immutable()",
        )
    if dialect == "sqlite":
        return ("DROP TRIGGER IF EXISTS trg_brain_agent_run_event_is_immutable",)
    return ()


def upgrade() -> None:
    op.create_table(
        "brain_agent_run_event",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String, nullable=False),
        sa.Column("step_idx", sa.Integer, nullable=False),
        sa.Column("kind", sa.String, nullable=False),
        sa.Column("payload", sa.JSON, nullable=False),
        sa.Column(
            "occurred_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ix_brain_agent_run_event_run", "brain_agent_run_event", ["run_id"])
    op.create_index(
        "ux_brain_agent_run_event_run_step",
        "brain_agent_run_event",
        ["run_id", "step_idx"],
        unique=True,
    )
    bind = op.get_bind()
    for stmt in _guard(bind.dialect.name):
        op.execute(stmt)

    # Backfill: copy every existing agent_replay_log row, preserving the fence.
    # Guarded so this migration also applies to a database that never had the
    # legacy table (a fresh create_all bootstrap only ever runs the head).
    if _table_exists(bind, "agent_replay_log"):
        op.execute(
            sa.text(
                "INSERT INTO brain_agent_run_event (run_id, step_idx, kind, payload, occurred_at) "
                "SELECT run_id, step_idx, kind, payload, occurred_at FROM agent_replay_log"
            )
        )


def downgrade() -> None:
    bind = op.get_bind()
    # Data-preserving: copy back any events not already in the legacy table
    # before dropping the new one, so a rollback loses no run history.
    if _table_exists(bind, "agent_replay_log"):
        op.execute(
            sa.text(
                "INSERT INTO agent_replay_log (run_id, step_idx, kind, payload, occurred_at) "
                "SELECT run_id, step_idx, kind, payload, occurred_at FROM brain_agent_run_event b "
                "WHERE NOT EXISTS ("
                "  SELECT 1 FROM agent_replay_log a "
                "  WHERE a.run_id = b.run_id AND a.step_idx = b.step_idx"
                ")"
            )
        )
    for stmt in _drop_guard(bind.dialect.name):
        op.execute(stmt)
    op.drop_index("ux_brain_agent_run_event_run_step", table_name="brain_agent_run_event")
    op.drop_index("ix_brain_agent_run_event_run", table_name="brain_agent_run_event")
    op.drop_table("brain_agent_run_event")


def _table_exists(bind, name: str) -> bool:
    return sa.inspect(bind).has_table(name)
