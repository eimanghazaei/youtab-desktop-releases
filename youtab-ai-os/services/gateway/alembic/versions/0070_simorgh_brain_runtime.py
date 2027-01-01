"""simorgh brain: cognitive run journal and write-through trace

Two tables behind ADR-0038. ``brain_run`` is one row per cognitive turn;
``brain_trace_event`` is the ordered steps inside it.

The trace is written through rather than buffered, so the schema has to make a
partially-written turn readable rather than treating it as corruption: the run
row is opened with ``outcome`` NULL and closed later, and
``ix_brain_run_tenant_open`` exists precisely so the CP-04 reaper can find runs
that were never closed without scanning history.

``engine_ref`` is stored for provenance and is deliberately absent from every
index and key. Continuity is keyed on ``(tenant_id, user_id, surface)``; if the
engine ever entered a key, replacing an engine would silently partition a
user's conversation, which is the failure ADR-0038 §4 exists to prevent.

Revision ID: 0070_simorgh_brain_runtime
Revises: 0069_flags_rollback_guard
"""

import sqlalchemy as sa
from alembic import op

revision = "0070_simorgh_brain_runtime"
# CP-01 was reviewed while a proposed 0069 migration existed, but that revision
# never landed.  Chain to the actual current main head so production has one
# readable Alembic graph rather than a dangling parent.
down_revision = "0068_workspace_authority"
# Rechained twice, for the same reason both times: this file is the unmerged
# sibling, so it is the one that moves.
#
# It was authored as 0056 against 0055_chat_engine_call_ledger, and
# 0056_agent_call_wallet_per_user then merged claiming that parent. Renumbering
# to 0063/0062 did not fix it — 0064_evict_the_shared_tenant had meanwhile
# merged claiming 0062_subscription_renewal too, so the fork simply moved with
# it. Two files with different names and the same down_revision is a fork git
# resolves cleanly and Alembic does not: `heads` returns two, and every
# migration command afterwards is ambiguous. A gate that reads only this branch
# cannot see it, because on this branch alone there is one head; the fork exists
# only in the merge of this branch into main.
#
# 0064-0067 are applied in production (production head is
# 0067_shared_tenant_is_empty), so inserting this revision between 0062 and 0064
# is not available — it would rewrite the ancestry of an applied migration.
# Appending to the end of the live chain is, and that is what this is.
#
# The parent is 0069_flags_rollback_guard, which arrives with PR #342 rather
# than 0068_workspace_authority, which is main's head today. Chaining to 0068
# would fork against #342's 0069 exactly as this file forked against 0064.
# Naming 0069 instead makes the ordering self-enforcing: until #342 merges the
# parent does not resolve, Alembic refuses the graph, and this branch's own
# migration gates stay red. A dependency CI cannot green over is safer than a
# fork no gate is watching for.
branch_labels = None
depends_on = None


# Three-way lockstep: this tuple, app/db/brain_models.py::BRAIN_OUTCOMES and
# app/brain/contracts.py::BrainOutcome. tests/brain/test_brain_outcome_lockstep.py
# fails if they drift.
_OUTCOMES: tuple[str, ...] = ("completed", "degraded", "failed", "refused")

# Mirrors app/db/brain_models.py::TERMINAL_STEP_PREDICATE. Duplicated rather
# than imported: a migration that imports application code stops being a
# faithful record of the schema at this revision the moment that code changes.
_TERMINAL_STEP_PREDICATE: str = "step = 'run_closed'"


# ---------------------------------------------------------------------------
# Terminal immutability, enforced by the database.
#
# The partial unique index already stops a second `run_closed`. It does not
# stop the two things below, and application code cannot stop either once
# somebody holds a psql prompt or a future caller reaches for the ORM:
#
#   * rewriting an already-closed run's terminal fields;
#   * appending an ordinary trace step after the run is terminal.
#
# The legitimate terminal transaction still works because it inserts
# `run_closed` while `outcome` is still NULL and applies the outcome
# afterwards — `BrainJournal.close_run` flushes in that order deliberately.
# ---------------------------------------------------------------------------

#: Every field that defines a terminal conclusion. Rewriting any of them after
#: the run is closed is refused.
_TERMINAL_FIELDS: tuple[str, ...] = (
    "outcome",
    "degradations",
    "failure_kind",
    "failure_detail",
    "engine_ref",
    "sovereignty_class",
    "selection_reason",
    "engine_substituted",
    "recall_count",
    "memory_written",
    "memory_disposition",
    "elapsed_ms",
    "finished_at",
)


#: Terminal fields whose PostgreSQL type has no equality operator, so a trigger
#: comparing them must cast. Duplicated in migration 0055 rather than imported,
#: and pinned by tests/brain/test_terminal_immutability.py.
_TERMINAL_JSON_FIELDS: tuple[str, ...] = ("degradations",)


def _pg_cast(field: str) -> str:
    return "::text" if field in _TERMINAL_JSON_FIELDS else ""


def _pg_terminal_guards() -> tuple[str, ...]:
    # `::text` on the JSON columns only. PostgreSQL's `json` type has no
    # equality operator and `IS DISTINCT FROM` resolves from `=` at parse time,
    # so an uncast comparison makes the trigger unplannable and every UPDATE to
    # brain_run aborts with `operator does not exist: json = json`. Migration
    # 0049 line 183 already casts its `sa.JSON()` column for this reason.
    changed = " OR ".join(
        f"OLD.{f}{_pg_cast(f)} IS DISTINCT FROM NEW.{f}{_pg_cast(f)}"
        for f in _TERMINAL_FIELDS
    )
    return (
        f"""
        CREATE OR REPLACE FUNCTION brain_run_terminal_is_immutable()
        RETURNS TRIGGER AS $$
        BEGIN
            IF OLD.outcome IS NOT NULL AND ({changed}) THEN
                RAISE EXCEPTION USING
                    ERRCODE = 'raise_exception',
                    MESSAGE = 'brain_run ' || OLD.brain_run_id
                        || ' is already terminal (' || OLD.outcome
                        || '); terminal fields are immutable';
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """,
        """
        CREATE TRIGGER trg_brain_run_terminal_is_immutable
        BEFORE UPDATE ON brain_run
        FOR EACH ROW EXECUTE FUNCTION brain_run_terminal_is_immutable();
        """,
        """
        CREATE OR REPLACE FUNCTION brain_trace_no_post_terminal_append()
        RETURNS TRIGGER AS $$
        DECLARE
            run_outcome TEXT;
        BEGIN
            SELECT outcome INTO run_outcome
            FROM brain_run WHERE brain_run_id = NEW.brain_run_id;
            IF run_outcome IS NOT NULL THEN
                RAISE EXCEPTION USING
                    ERRCODE = 'raise_exception',
                    MESSAGE = 'brain_run ' || NEW.brain_run_id
                        || ' is already terminal (' || run_outcome
                        || '); no further trace events';
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """,
        """
        CREATE TRIGGER trg_brain_trace_no_post_terminal_append
        BEFORE INSERT ON brain_trace_event
        FOR EACH ROW EXECUTE FUNCTION brain_trace_no_post_terminal_append();
        """,
    )


def _sqlite_terminal_guards() -> tuple[str, ...]:
    changed = " OR ".join(f"OLD.{f} IS NOT NEW.{f}" for f in _TERMINAL_FIELDS)
    return (
        f"""
        CREATE TRIGGER trg_brain_run_terminal_is_immutable
        BEFORE UPDATE ON brain_run
        FOR EACH ROW WHEN OLD.outcome IS NOT NULL AND ({changed})
        BEGIN
            SELECT RAISE(ABORT, 'brain_run is already terminal; fields are immutable');
        END;
        """,
        """
        CREATE TRIGGER trg_brain_trace_no_post_terminal_append
        BEFORE INSERT ON brain_trace_event
        FOR EACH ROW WHEN (
            SELECT outcome FROM brain_run
            WHERE brain_run_id = NEW.brain_run_id
        ) IS NOT NULL
        BEGIN
            SELECT RAISE(ABORT, 'brain_run is already terminal; no further trace events');
        END;
        """,
    )


def _terminal_guard_statements(dialect: str) -> tuple[str, ...]:
    if dialect == "postgresql":
        return _pg_terminal_guards()
    if dialect == "sqlite":
        return _sqlite_terminal_guards()
    return ()


def _drop_terminal_guard_statements(dialect: str) -> tuple[str, ...]:
    if dialect == "postgresql":
        return (
            "DROP TRIGGER IF EXISTS trg_brain_trace_no_post_terminal_append ON brain_trace_event",
            "DROP TRIGGER IF EXISTS trg_brain_run_terminal_is_immutable ON brain_run",
            "DROP FUNCTION IF EXISTS brain_trace_no_post_terminal_append()",
            "DROP FUNCTION IF EXISTS brain_run_terminal_is_immutable()",
        )
    if dialect == "sqlite":
        return (
            "DROP TRIGGER IF EXISTS trg_brain_trace_no_post_terminal_append",
            "DROP TRIGGER IF EXISTS trg_brain_run_terminal_is_immutable",
        )
    return ()


def _quoted_in(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in values)


def upgrade() -> None:
    op.create_table(
        "brain_run",
        sa.Column("brain_run_id", sa.String(length=64), primary_key=True),
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("surface", sa.String(length=32), nullable=False),
        sa.Column("session_id", sa.String(length=64), nullable=True),
        sa.Column("thread_id", sa.String(length=64), nullable=True),
        sa.Column("objective_id", sa.String(length=64), nullable=True),
        sa.Column(
            "brain_name",
            sa.String(length=32),
            nullable=False,
            server_default="Simorgh",
        ),
        sa.Column(
            "identity_revision", sa.SmallInteger(), nullable=False, server_default="1"
        ),
        sa.Column("engine_ref", sa.String(length=128), nullable=True),
        sa.Column("sovereignty_class", sa.String(length=32), nullable=True),
        sa.Column("selection_reason", sa.String(length=128), nullable=True),
        sa.Column(
            "engine_substituted",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        # NULL while the turn is in flight. A closed turn always names its
        # outcome; there is no implicit fifth state.
        sa.Column("outcome", sa.String(length=16), nullable=True),
        sa.Column("degradations", sa.JSON(), nullable=False),
        sa.Column("failure_kind", sa.String(length=48), nullable=True),
        sa.Column("failure_detail", sa.Text(), nullable=True),
        sa.Column("recall_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "memory_written", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        # Why memory_written holds the value it does. Terminal alongside it, so
        # the two are written once and together and cannot drift.
        sa.Column(
            "memory_disposition",
            sa.String(length=32),
            nullable=False,
            server_default="not_attempted",
        ),
        sa.Column("elapsed_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            f"outcome IS NULL OR outcome IN ({_quoted_in(_OUTCOMES)})",
            name="ck_brain_run_outcome",
        ),
    )
    op.create_index("ix_brain_run_request", "brain_run", ["request_id"])
    op.create_index("ix_brain_run_tenant", "brain_run", ["tenant_id"])
    op.create_index("ix_brain_run_user", "brain_run", ["user_id"])
    op.create_index("ix_brain_run_thread", "brain_run", ["thread_id"])
    op.create_index("ix_brain_run_objective", "brain_run", ["objective_id"])
    op.create_index("ix_brain_run_outcome", "brain_run", ["outcome"])
    op.create_index(
        "ix_brain_run_tenant_open",
        "brain_run",
        ["tenant_id", "finished_at", "started_at"],
    )
    op.create_index(
        "ix_brain_run_namespace",
        "brain_run",
        ["tenant_id", "user_id", "surface", "started_at"],
    )

    op.create_table(
        "brain_trace_event",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        # RESTRICT, not CASCADE: a trace event is audit evidence, and deleting a
        # run must not silently take the record of what it did. The FK also
        # closes an orphan path — when the run row was never committed, appends
        # for it are refused by the database rather than accumulating.
        sa.Column(
            "brain_run_id",
            sa.String(length=64),
            sa.ForeignKey("brain_run.brain_run_id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("step_index", sa.Integer(), nullable=False),
        sa.Column("step", sa.String(length=64), nullable=False),
        sa.Column("detail", sa.JSON(), nullable=False),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_brain_trace_run", "brain_trace_event", ["brain_run_id"])
    op.create_index(
        "ux_brain_trace_run_step",
        "brain_trace_event",
        ["brain_run_id", "step_index"],
        unique=True,
    )
    # At most one terminal event per run, enforced by the database. The index
    # above cannot express it — a second closer would just take the next
    # step_index — so a partial unique index carries the invariant instead.
    # Predicate text is identical to app/db/brain_models.py's
    # TERMINAL_STEP_PREDICATE; drift between them is an alembic-check failure.
    op.create_index(
        "ux_brain_trace_one_terminal",
        "brain_trace_event",
        ["brain_run_id"],
        unique=True,
        postgresql_where=sa.text(_TERMINAL_STEP_PREDICATE),
        sqlite_where=sa.text(_TERMINAL_STEP_PREDICATE),
    )

    dialect = op.get_bind().dialect.name
    for statement in _terminal_guard_statements(dialect):
        op.execute(statement)


def downgrade() -> None:
    dialect = op.get_bind().dialect.name
    for statement in _drop_terminal_guard_statements(dialect):
        op.execute(statement)

    op.drop_index("ux_brain_trace_one_terminal", table_name="brain_trace_event")
    op.drop_index("ux_brain_trace_run_step", table_name="brain_trace_event")
    op.drop_index("ix_brain_trace_run", table_name="brain_trace_event")
    op.drop_table("brain_trace_event")

    op.drop_index("ix_brain_run_namespace", table_name="brain_run")
    op.drop_index("ix_brain_run_tenant_open", table_name="brain_run")
    op.drop_index("ix_brain_run_outcome", table_name="brain_run")
    op.drop_index("ix_brain_run_objective", table_name="brain_run")
    op.drop_index("ix_brain_run_thread", table_name="brain_run")
    op.drop_index("ix_brain_run_user", table_name="brain_run")
    op.drop_index("ix_brain_run_tenant", table_name="brain_run")
    op.drop_index("ix_brain_run_request", table_name="brain_run")
    op.drop_table("brain_run")
