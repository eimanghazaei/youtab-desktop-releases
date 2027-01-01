"""Cognitive Ledger write-side: tamper-evident hash chain on brain_trace_event.

Revision ID: 0098_brain_trace_hash_chain
Revises: 0097_linked_memory_rls

Adds ``event_hash`` / ``prev_hash`` / ``hash_version`` to ``brain_trace_event``,
deterministically backfills the chain for existing rows, and installs a
``BEFORE UPDATE`` trigger making trace rows immutable in place. The chaining
algorithm is duplicated here rather than imported: a migration must describe the
schema at its own revision, not follow application code that may change later.
``tests/brain/test_brain_hash_chain_pg.py`` pins the two together by asserting
the app verifier (``app/brain/ledger_hashchain.py``) accepts the rows this
backfill produces.

Backfill reads through a typed table so ``detail`` deserializes to a dict and
``occurred_at`` to a datetime on both backends — the same shapes the write path
and the verifier hash — so a backfilled row and a natively written row are
indistinguishable to the verifier. The trigger is installed *after* the backfill
so the backfill's own UPDATEs are not refused by it.
"""

from __future__ import annotations

import hashlib
import json

import sqlalchemy as sa
from alembic import op

revision = "0098_brain_trace_hash_chain"
down_revision = "0097_linked_memory_rls"
branch_labels = None
depends_on = None

# --- chaining algorithm (kept byte-identical to app/brain/ledger_hashchain) ---
_HASH_VERSION = 1
_DOMAIN = "simorgh-brain-ledger"


def _genesis_root(brain_run_id: str, hash_version: int = _HASH_VERSION) -> str:
    material = f"{_DOMAIN}|v{hash_version}|genesis|{brain_run_id}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _event_hash(
    *, brain_run_id, step_index, step, detail, prev_hash, hash_version=_HASH_VERSION
) -> str:
    payload = json.dumps(
        {
            "v": hash_version,
            "run": brain_run_id,
            "i": step_index,
            "step": step,
            "detail": detail,
            "prev": prev_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _trace_table() -> sa.Table:
    """A typed view of the columns we read/write, so JSON→dict and
    timestamp→datetime round-trip identically on PostgreSQL and SQLite."""

    return sa.Table(
        "brain_trace_event",
        sa.MetaData(),
        sa.Column("brain_run_id", sa.String(64)),
        sa.Column("step_index", sa.Integer),
        sa.Column("step", sa.String(64)),
        sa.Column("detail", sa.JSON),
        sa.Column("occurred_at", sa.DateTime(timezone=True)),
        sa.Column("event_hash", sa.String(64)),
        sa.Column("prev_hash", sa.String(64)),
        sa.Column("hash_version", sa.SmallInteger),
    )


def _row_guard_statements(dialect: str) -> tuple[str, ...]:
    if dialect == "postgresql":
        return (
            """
            CREATE OR REPLACE FUNCTION brain_trace_row_is_immutable()
            RETURNS TRIGGER AS $$
            BEGIN
                RAISE EXCEPTION USING
                    ERRCODE = 'raise_exception',
                    MESSAGE = 'brain_trace_event ' || OLD.brain_run_id || '#'
                        || OLD.step_index || ' is append-only; rows are immutable';
            END;
            $$ LANGUAGE plpgsql;
            """,
            """
            CREATE TRIGGER trg_brain_trace_row_is_immutable
            BEFORE UPDATE ON brain_trace_event
            FOR EACH ROW EXECUTE FUNCTION brain_trace_row_is_immutable();
            """,
        )
    if dialect == "sqlite":
        return (
            """
            CREATE TRIGGER trg_brain_trace_row_is_immutable
            BEFORE UPDATE ON brain_trace_event
            FOR EACH ROW
            BEGIN
                SELECT RAISE(ABORT, 'brain_trace_event is append-only; rows are immutable');
            END;
            """,
        )
    return ()


def _drop_row_guard_statements(dialect: str) -> tuple[str, ...]:
    if dialect == "postgresql":
        return (
            "DROP TRIGGER IF EXISTS trg_brain_trace_row_is_immutable ON brain_trace_event",
            "DROP FUNCTION IF EXISTS brain_trace_row_is_immutable()",
        )
    if dialect == "sqlite":
        return ("DROP TRIGGER IF EXISTS trg_brain_trace_row_is_immutable",)
    return ()


def upgrade() -> None:
    bind = op.get_bind()
    op.add_column("brain_trace_event", sa.Column("event_hash", sa.String(64), nullable=True))
    op.add_column("brain_trace_event", sa.Column("prev_hash", sa.String(64), nullable=True))
    op.add_column("brain_trace_event", sa.Column("hash_version", sa.SmallInteger(), nullable=True))

    # Deterministic backfill, per run, in step order — before the immutability
    # trigger is installed so these UPDATEs are permitted.
    tbl = _trace_table()
    rows = bind.execute(
        sa.select(tbl.c.brain_run_id, tbl.c.step_index, tbl.c.step, tbl.c.detail).order_by(
            tbl.c.brain_run_id, tbl.c.step_index
        )
    ).fetchall()

    prev_by_run: dict[str, str] = {}
    for r in rows:
        run_id = r.brain_run_id
        prev = prev_by_run.get(run_id) or _genesis_root(run_id)
        ehash = _event_hash(
            brain_run_id=run_id,
            step_index=r.step_index,
            step=r.step,
            detail=dict(r.detail or {}),
            prev_hash=prev,
        )
        bind.execute(
            tbl.update()
            .where(tbl.c.brain_run_id == run_id)
            .where(tbl.c.step_index == r.step_index)
            .values(event_hash=ehash, prev_hash=prev, hash_version=_HASH_VERSION)
        )
        prev_by_run[run_id] = ehash

    for stmt in _row_guard_statements(bind.dialect.name):
        op.execute(stmt)


def downgrade() -> None:
    bind = op.get_bind()
    for stmt in _drop_row_guard_statements(bind.dialect.name):
        op.execute(stmt)
    op.drop_column("brain_trace_event", "hash_version")
    op.drop_column("brain_trace_event", "prev_hash")
    op.drop_column("brain_trace_event", "event_hash")
