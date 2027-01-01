"""Persistence for the Simorgh Brain runtime (ADR-0038 §7).

Two tables:

- ``brain_run`` — one row per cognitive turn, opened before inference and
  closed with its terminal outcome.
- ``brain_trace_event`` — the ordered steps inside a turn, **written through
  as they happen**.

The write-through discipline is the point, not an implementation detail. The
agent runtime's replay log buffers every step in memory and flushes once in a
``finally`` block, so a process killed mid-run loses the whole trace and
leaves its run row stuck at ``running`` forever. That failure mode is exactly
what CP-04 recovery has to reason about, so the Brain does not repeat it: a
turn killed at step 4 leaves four rows and an open run that a reaper can find.

``engine_ref`` is recorded on the run for provenance. It is deliberately NOT
part of any key, index or namespace: memory continuity is keyed on
``(tenant_id, user_id, surface)`` so replacing an Engine cannot move, split or
orphan a conversation (ADR-0038 §4).
"""

from __future__ import annotations

from app.db.database import Base
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    event,
    func,
    text,
)

#: Mirrors ``app.brain.contracts.BrainOutcome``. Kept as a tuple here so the
#: migration's CHECK constraint, the ORM and the enum stay in three-way
#: lockstep — the same discipline ``cognitive_loop_models`` uses.
BRAIN_OUTCOMES: tuple[str, ...] = ("completed", "degraded", "failed", "refused")

#: The predicate behind the one-terminal-event-per-run partial unique index.
#: Kept as a constant so the ORM and migration 0056 render the same SQL text;
#: a difference here would show up as ORM/migration drift, not as a bug.
TERMINAL_STEP_PREDICATE: str = "step = 'run_closed'"


class BrainRun(Base):
    """One cognitive turn.

    Opened with ``outcome=None`` before inference and closed afterwards. An
    open row whose ``finished_at`` is NULL and whose ``started_at`` is old is
    an orphan, and is discoverable by index rather than by full scan.
    """

    __tablename__ = "brain_run"

    brain_run_id = Column(String(64), primary_key=True)
    request_id = Column(String(64), nullable=False)

    # ---- principal (the memory namespace, engine-free by construction) ----
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=False)
    surface = Column(String(32), nullable=False)
    session_id = Column(String(64), nullable=True)
    thread_id = Column(String(64), nullable=True)

    # Set from CP-04 onward. NULL means a single-turn request with no
    # standing objective behind it.
    objective_id = Column(String(64), nullable=True)

    # ---- identity (never engine-derived) ---------------------------------
    brain_name = Column(String(32), nullable=False, server_default="Simorgh")
    identity_revision = Column(SmallInteger, nullable=False, server_default="1")

    # ---- decision (provenance only) --------------------------------------
    engine_ref = Column(String(128), nullable=True)
    sovereignty_class = Column(String(32), nullable=True)
    selection_reason = Column(String(128), nullable=True)
    engine_substituted = Column(Boolean, nullable=False, server_default="0")

    # ---- outcome ----------------------------------------------------------
    # NULL while the turn is in flight; one of BRAIN_OUTCOMES once closed.
    outcome = Column(String(16), nullable=True)
    degradations = Column(JSON, nullable=False, default=list)
    failure_kind = Column(String(48), nullable=True)
    failure_detail = Column(Text, nullable=True)

    # ---- observability ----------------------------------------------------
    recall_count = Column(Integer, nullable=False, server_default="0")
    memory_written = Column(Boolean, nullable=False, server_default="0")
    #: Why ``memory_written`` holds the value it does. A boolean cannot
    #: distinguish "policy declined to store this turn" from "the store
    #: failed" from "everything persisted", and the first two both used to be
    #: recorded as success. Both columns are terminal, so they are written
    #: once, together, and can never be reconciled afterwards — which is
    #: exactly why they must not be able to disagree in the first place.
    memory_disposition = Column(String(32), nullable=False, server_default="not_attempted")
    elapsed_ms = Column(Float, nullable=False, server_default="0")

    started_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    finished_at = Column(DateTime(timezone=True), nullable=True)

    # Every index is named explicitly and matches migration 0056 exactly.
    #
    # `index=True` on a column would be shorter, but SQLAlchemy would name the
    # result `ix_brain_run_request_id` while the migration names it
    # `ix_brain_run_request`. Both paths build this schema — migrations in
    # production, `create_all` in the bootstrap and test paths — so a name that
    # differs between them produces a database whose downgrade cannot run:
    # `DROP INDEX ix_brain_trace_run` against an index that was created under
    # the ORM's name instead. CI caught exactly that on the first run of this
    # migration, and `tests/brain/test_brain_index_lockstep.py` now pins the
    # two lists together.
    __table_args__ = (
        # Same lockstep reasoning as the indexes, for the same reason: the
        # migration declares this CHECK, so the ORM must too or `alembic check`
        # autogenerates a `remove_constraint` against a live database and the
        # drift gate fails. NULL is permitted because an in-flight turn has no
        # outcome yet — that is what makes an interrupted run discoverable.
        CheckConstraint(
            "outcome IS NULL OR outcome IN " f"({', '.join(repr(o) for o in BRAIN_OUTCOMES)})",
            name="ck_brain_run_outcome",
        ),
        Index("ix_brain_run_request", "request_id"),
        Index("ix_brain_run_tenant", "tenant_id"),
        Index("ix_brain_run_user", "user_id"),
        Index("ix_brain_run_thread", "thread_id"),
        Index("ix_brain_run_objective", "objective_id"),
        Index("ix_brain_run_outcome", "outcome"),
        # Orphan sweep: open runs for a tenant, oldest first. Without this the
        # CP-04 reaper would table-scan every completed turn ever recorded.
        Index("ix_brain_run_tenant_open", "tenant_id", "finished_at", "started_at"),
        # Continuity lookup keyed on the namespace, never on the engine.
        Index("ix_brain_run_namespace", "tenant_id", "user_id", "surface", "started_at"),
    )


class BrainTraceEventRow(Base):
    """One ordered step inside a turn.

    ``(brain_run_id, step_index)`` is unique so a retried write cannot
    duplicate a step, which keeps the trace replayable after a partial
    failure.
    """

    __tablename__ = "brain_trace_event"

    id = Column(Integer, primary_key=True, autoincrement=True)
    # FK with RESTRICT rather than CASCADE, deliberately. A trace event is
    # audit evidence: if deleting a run silently took its trace with it, the
    # one record that explains what a turn did would vanish exactly when
    # somebody deleted the turn. RESTRICT makes removing a run a decision
    # somebody has to make about its evidence too.
    #
    # The FK also closes an orphan path the application could not: when
    # `open_run` fails to commit, every subsequent append for that run is
    # refused by the database instead of accumulating events belonging to a run
    # that does not exist.
    brain_run_id = Column(
        String(64),
        ForeignKey("brain_run.brain_run_id", ondelete="RESTRICT"),
        nullable=False,
    )
    step_index = Column(Integer, nullable=False)
    step = Column(String(64), nullable=False)
    detail = Column(JSON, nullable=False, default=dict)
    occurred_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    # ---- tamper-evident hash chain (migration 0098) -----------------------
    # Written at append time by ``app/brain/ledger_hashchain.py``: ``event_hash``
    # is SHA-256 over this event's canonical payload, ``prev_hash`` chains to the
    # previous event (or the run's genesis root at index 0), ``hash_version``
    # tags the algorithm. The ``trg_brain_trace_row_is_immutable`` trigger below
    # makes these rows immutable in place; deletion stays physically possible but
    # is *detected* by the chain verifier. Nullable so the 0098 backfill can fill
    # existing rows; the write path always sets all three on new events.
    event_hash = Column(String(64), nullable=True)
    prev_hash = Column(String(64), nullable=True)
    hash_version = Column(SmallInteger, nullable=True)

    __table_args__ = (
        Index("ix_brain_trace_run", "brain_run_id"),
        Index("ux_brain_trace_run_step", "brain_run_id", "step_index", unique=True),
        # At most one terminal event per run, enforced by the database rather
        # than by whichever caller happens to reach `close_run` first. The
        # uniqueness on (run, step_index) above cannot express this: a second
        # closer would simply take the next index and land a duplicate
        # `run_closed`. Partial, because every other step legitimately repeats.
        #
        # Predicate duplicated per dialect because a partial index is
        # dialect-specific DDL. Both are the same predicate, and migration 0056
        # renders it identically; `tests/brain/test_brain_index_lockstep.py`
        # pins ORM and migration together so they cannot drift.
        Index(
            "ux_brain_trace_one_terminal",
            "brain_run_id",
            unique=True,
            postgresql_where=text(TERMINAL_STEP_PREDICATE),
            sqlite_where=text(TERMINAL_STEP_PREDICATE),
        ),
    )


# ---------------------------------------------------------------------------
# Terminal immutability, enforced by the database on both build paths.
#
# Migration 0056 installs these for the production schema. `create_all` — used
# by the schema bootstrap and by tests — would otherwise produce a database
# that accepts writes the real one refuses, so the same statements are attached
# as `after_create` DDL here. The text is duplicated in the migration rather
# than imported (a migration that imports application code stops describing the
# schema at its own revision), and
# `tests/brain/test_brain_terminal_immutability.py` compares the two.
# ---------------------------------------------------------------------------

#: Every field that defines a terminal conclusion. Rewriting any of them after
#: the run is closed is refused.
TERMINAL_FIELDS: tuple[str, ...] = (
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
#: comparing them must cast. Duplicated in migration 0056 rather than imported,
#: and pinned by tests/brain/test_terminal_immutability.py.
TERMINAL_JSON_FIELDS: tuple[str, ...] = ("degradations",)


def _pg_cast(field: str) -> str:
    return "::text" if field in TERMINAL_JSON_FIELDS else ""


def _pg_terminal_guards() -> tuple[str, ...]:
    # `::text` on the JSON columns, and only on those.
    #
    # PostgreSQL's `json` type has no equality operator, and `IS DISTINCT FROM`
    # is resolved from `=` during parse analysis — before any row is examined
    # and regardless of short-circuiting. An uncast `OLD.degradations IS
    # DISTINCT FROM NEW.degradations` therefore makes the whole trigger
    # unplannable, so *every* UPDATE to brain_run aborts with
    # `operator does not exist: json = json`. A guard that stops terminal state
    # from ever existing is worse than no guard at all, and SQLite cannot see
    # the problem because it compares the values as TEXT.
    #
    # This is not a new discovery: migration 0049 line 183 already writes
    # `NEW.config::text IS DISTINCT FROM OLD.config::text` for its `sa.JSON()`
    # column while leaving every scalar column uncast. 0055 dropped that cast
    # and this restores it.
    changed = " OR ".join(
        f"OLD.{f}{_pg_cast(f)} IS DISTINCT FROM NEW.{f}{_pg_cast(f)}" for f in TERMINAL_FIELDS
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
    changed = " OR ".join(f"OLD.{f} IS NOT NEW.{f}" for f in TERMINAL_FIELDS)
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


def _pg_row_immutability_guard() -> tuple[str, ...]:
    """Make ``brain_trace_event`` rows immutable in place (PostgreSQL).

    The hash chain's evidentiary value depends on a written event never being
    edited. Deletion is left possible (retention and test teardown need it) and
    is caught instead by the chain verifier; an in-place UPDATE is refused here.
    """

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


def _sqlite_row_immutability_guard() -> tuple[str, ...]:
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


def _row_immutability_statements(dialect: str) -> tuple[str, ...]:
    if dialect == "postgresql":
        return _pg_row_immutability_guard()
    if dialect == "sqlite":
        return _sqlite_row_immutability_guard()
    return ()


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


def _drop_row_immutability_statements(dialect: str) -> tuple[str, ...]:
    if dialect == "postgresql":
        return (
            "DROP TRIGGER IF EXISTS trg_brain_trace_row_is_immutable ON brain_trace_event",
            "DROP FUNCTION IF EXISTS brain_trace_row_is_immutable()",
        )
    if dialect == "sqlite":
        return ("DROP TRIGGER IF EXISTS trg_brain_trace_row_is_immutable",)
    return ()


def _install_terminal_guards(target, connection, **kw) -> None:
    """Attach the guards once, after the second of the two tables exists.

    Keyed on ``brain_trace_event`` because the append guard reads
    ``brain_run``: installing it earlier would reference a table that does not
    exist yet.
    """

    # `text()`, not `exec_driver_sql`. The latter hands the string straight to
    # the DBAPI, and psycopg2 reads `%` as a parameter placeholder — which made
    # the whole `create_all` path die with "immutabledict is not a sequence" the
    # first time this ran against PostgreSQL. The plpgsql below no longer
    # contains `%` at all, but going through `text()` also makes this path
    # execute the DDL exactly the way `op.execute` does in migration 0056, so
    # the two build paths cannot diverge on driver semantics either.
    for statement in _terminal_guard_statements(connection.dialect.name):
        connection.execute(text(statement))
    # Row-level immutability for the hash chain. Installed on the same
    # `after_create` so `create_all` (tests, bootstrap) matches what migration
    # 0098 installs for production; no existing rows exist on `create_all`, so
    # there is nothing to backfill before the trigger goes on.
    for statement in _row_immutability_statements(connection.dialect.name):
        connection.execute(text(statement))


event.listen(BrainTraceEventRow.__table__, "after_create", _install_terminal_guards)


# ---------------------------------------------------------------------------
# Corrections as new immutable events (migration 0099).
#
# A correction never edits or deletes the event it supersedes. It is an
# append-only row referencing the target by (run, step_index, event_hash),
# carrying its own chained hash, and is refused at the database if it is edited
# in place or recorded by a principal who does not own the target run.
# ---------------------------------------------------------------------------


class BrainTraceCorrectionRow(Base):
    """An append-only correction that supersedes a ``brain_trace_event`` without
    modifying it. See :mod:`app.brain.ledger_corrections`."""

    __tablename__ = "brain_trace_correction"

    id = Column(Integer, primary_key=True, autoincrement=True)
    correction_id = Column(String(64), nullable=False)
    brain_run_id = Column(
        String(64),
        ForeignKey("brain_run.brain_run_id", ondelete="RESTRICT"),
        nullable=False,
    )
    target_step_index = Column(Integer, nullable=False)
    target_event_hash = Column(String(64), nullable=False)
    corrected_detail = Column(JSON, nullable=False, default=dict)
    reason = Column(Text, nullable=False)
    correcting_tenant_id = Column(String(64), nullable=False)
    correcting_user_id = Column(String(64), nullable=False)
    correcting_surface = Column(String(32), nullable=True)
    authority_decision_id = Column(String(64), nullable=False)
    correction_seq = Column(Integer, nullable=False)
    prev_correction_hash = Column(String(64), nullable=False)
    correction_hash = Column(String(64), nullable=False)
    hash_version = Column(SmallInteger, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index("ux_brain_correction_id", "correction_id", unique=True),
        Index(
            "ux_brain_correction_seq",
            "brain_run_id",
            "target_step_index",
            "correction_seq",
            unique=True,
        ),
        Index("ix_brain_correction_run", "brain_run_id"),
    )


def _pg_correction_guards() -> tuple[str, ...]:
    return (
        """
        CREATE OR REPLACE FUNCTION brain_correction_is_immutable()
        RETURNS TRIGGER AS $$
        BEGIN
            RAISE EXCEPTION USING
                ERRCODE = 'raise_exception',
                MESSAGE = 'brain_trace_correction ' || OLD.correction_id
                    || ' is append-only; corrections are immutable';
        END;
        $$ LANGUAGE plpgsql;
        """,
        """
        CREATE TRIGGER trg_brain_correction_is_immutable
        BEFORE UPDATE ON brain_trace_correction
        FOR EACH ROW EXECUTE FUNCTION brain_correction_is_immutable();
        """,
        """
        CREATE OR REPLACE FUNCTION brain_correction_scope_guard()
        RETURNS TRIGGER AS $$
        DECLARE
            run_tenant TEXT;
            run_user TEXT;
        BEGIN
            SELECT tenant_id, user_id INTO run_tenant, run_user
            FROM brain_run WHERE brain_run_id = NEW.brain_run_id;
            IF run_tenant IS NULL THEN
                RAISE EXCEPTION USING ERRCODE='raise_exception',
                    MESSAGE='correction targets unknown run ' || NEW.brain_run_id;
            END IF;
            IF NEW.correcting_tenant_id IS DISTINCT FROM run_tenant
               OR NEW.correcting_user_id IS DISTINCT FROM run_user THEN
                RAISE EXCEPTION USING ERRCODE='raise_exception',
                    MESSAGE='cross-scope correction refused for run ' || NEW.brain_run_id;
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """,
        """
        CREATE TRIGGER trg_brain_correction_scope_guard
        BEFORE INSERT ON brain_trace_correction
        FOR EACH ROW EXECUTE FUNCTION brain_correction_scope_guard();
        """,
    )


def _sqlite_correction_guards() -> tuple[str, ...]:
    return (
        """
        CREATE TRIGGER trg_brain_correction_is_immutable
        BEFORE UPDATE ON brain_trace_correction
        FOR EACH ROW
        BEGIN
            SELECT RAISE(ABORT, 'brain_trace_correction is append-only; corrections are immutable');
        END;
        """,
        """
        CREATE TRIGGER trg_brain_correction_scope_guard
        BEFORE INSERT ON brain_trace_correction
        FOR EACH ROW WHEN (
            (SELECT tenant_id FROM brain_run WHERE brain_run_id = NEW.brain_run_id) IS NULL
            OR NEW.correcting_tenant_id IS NOT (SELECT tenant_id FROM brain_run WHERE brain_run_id = NEW.brain_run_id)
            OR NEW.correcting_user_id IS NOT (SELECT user_id FROM brain_run WHERE brain_run_id = NEW.brain_run_id)
        )
        BEGIN
            SELECT RAISE(ABORT, 'cross-scope correction refused');
        END;
        """,
    )


def _correction_guard_statements(dialect: str) -> tuple[str, ...]:
    if dialect == "postgresql":
        return _pg_correction_guards()
    if dialect == "sqlite":
        return _sqlite_correction_guards()
    return ()


def _install_correction_guards(target, connection, **kw) -> None:
    for statement in _correction_guard_statements(connection.dialect.name):
        connection.execute(text(statement))


event.listen(BrainTraceCorrectionRow.__table__, "after_create", _install_correction_guards)


# ---------------------------------------------------------------------------
# Signed-anchor + signing-key metadata (migration 0100).
#
# Public key material and signed-root pointers only — never a private key, never
# a second Ledger. The anchor row is append-only (BEFORE UPDATE trigger); the
# signing-key row is mutable for rotation/revocation status transitions.
# ---------------------------------------------------------------------------


class BrainLedgerSigningKey(Base):
    """PUBLIC signing-key metadata driving the offline keyring + revocation."""

    __tablename__ = "brain_ledger_signing_key"

    key_id = Column(String(64), primary_key=True)
    algorithm = Column(String(32), nullable=False)
    public_key_pem = Column(Text, nullable=False)
    fingerprint = Column(String(64), nullable=False)
    status = Column(String(16), nullable=False, server_default="active")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    revoked_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        CheckConstraint("status IN ('active','rotated','revoked')", name="ck_signing_key_status"),
    )


class BrainLedgerAnchorRow(Base):
    """A persisted signed-root pointer. Append-only; one per (run, epoch)."""

    __tablename__ = "brain_ledger_anchor"

    id = Column(Integer, primary_key=True, autoincrement=True)
    anchor_id = Column(String(80), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    brain_run_id = Column(
        String(64), ForeignKey("brain_run.brain_run_id", ondelete="RESTRICT"), nullable=False
    )
    epoch = Column(Integer, nullable=False)
    merkle_root = Column(String(64), nullable=False)
    event_count = Column(Integer, nullable=False)
    prev_anchor_sha256 = Column(String(64), nullable=True)
    key_id = Column(String(64), nullable=False)
    fingerprint = Column(String(64), nullable=False)
    signed_at = Column(String(40), nullable=False)
    hash_version = Column(SmallInteger, nullable=False)
    signature_hex = Column(Text, nullable=False)
    store_key = Column(Text, nullable=False)
    store_sha256 = Column(String(64), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index("ux_brain_ledger_anchor_id", "anchor_id", unique=True),
        Index("ux_brain_ledger_anchor_run_epoch", "brain_run_id", "epoch", unique=True),
        Index("ix_brain_ledger_anchor_tenant", "tenant_id"),
    )


def _pg_anchor_guard() -> tuple[str, ...]:
    return (
        """
        CREATE OR REPLACE FUNCTION brain_ledger_anchor_is_immutable()
        RETURNS TRIGGER AS $$
        BEGIN
            RAISE EXCEPTION USING ERRCODE='raise_exception',
                MESSAGE='brain_ledger_anchor ' || OLD.anchor_id
                    || ' is append-only; signed anchors are immutable';
        END;
        $$ LANGUAGE plpgsql;
        """,
        """
        CREATE TRIGGER trg_brain_ledger_anchor_is_immutable
        BEFORE UPDATE ON brain_ledger_anchor
        FOR EACH ROW EXECUTE FUNCTION brain_ledger_anchor_is_immutable();
        """,
    )


def _sqlite_anchor_guard() -> tuple[str, ...]:
    return (
        """
        CREATE TRIGGER trg_brain_ledger_anchor_is_immutable
        BEFORE UPDATE ON brain_ledger_anchor
        FOR EACH ROW
        BEGIN
            SELECT RAISE(ABORT, 'brain_ledger_anchor is append-only; signed anchors are immutable');
        END;
        """,
    )


def _install_anchor_guard(target, connection, **kw) -> None:
    dialect = connection.dialect.name
    stmts = (
        _pg_anchor_guard()
        if dialect == "postgresql"
        else _sqlite_anchor_guard()
        if dialect == "sqlite"
        else ()
    )
    for statement in stmts:
        connection.execute(text(statement))


event.listen(BrainLedgerAnchorRow.__table__, "after_create", _install_anchor_guard)


# ---------------------------------------------------------------------------
# Agent-run replay events (migration 0101) — converged from the retired
# ``agent_replay_log`` / ``app.agents.replay``.
#
# The Cognitive Ledger is the one authority for durable execution trace. Agent
# runs are a distinct domain from Brain turns (a run is keyed by
# ``agent_runs.id``, a turn by ``brain_run.brain_run_id``), so their step-level
# events live in this dedicated Ledger-owned table rather than in
# ``brain_trace_event``. Append-only, ``UNIQUE(run_id, step_idx)`` is the zombie
# fence, ``MAX(occurred_at)`` is the liveness signal, ``MAX(step_idx)+1`` is the
# resume high-water mark. Schema is byte-for-byte the shape ``agent_replay_log``
# carried, so the data-preserving migration is a copy, not a reshape.
# ---------------------------------------------------------------------------


class BrainAgentRunEventRow(Base):
    """An append-only step-level log of a single agent run (Ledger-owned).

    Written through :class:`app.brain.agent_run_ledger.ReplayLog`. One row per
    step; ``(run_id, step_idx)`` is unique, which is both the ordering key and
    the fence a zombie worker collides with. Rows are immutable in place (the
    ``BEFORE UPDATE`` guard below), matching the append-only discipline of the
    other Ledger tables; deletion stays possible for retention/teardown and is
    governed by the ACL withholding DELETE from the runtime role.
    """

    __tablename__ = "brain_agent_run_event"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String, nullable=False)
    step_idx = Column(Integer, nullable=False)
    kind = Column(String, nullable=False)  # 'model_call'|'tool_call'|'memory_op'|'rng'|'note'|...
    payload = Column(JSON, default=dict, nullable=False)
    occurred_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        # Names match migration 0101 exactly so ORM create_all and the migration
        # produce identical index names (no ORM/migration drift).
        Index("ix_brain_agent_run_event_run", "run_id"),
        Index("ux_brain_agent_run_event_run_step", "run_id", "step_idx", unique=True),
    )


def _pg_agent_run_event_guard() -> tuple[str, ...]:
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


def _sqlite_agent_run_event_guard() -> tuple[str, ...]:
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


def _install_agent_run_event_guard(target, connection, **kw) -> None:
    dialect = connection.dialect.name
    stmts = (
        _pg_agent_run_event_guard()
        if dialect == "postgresql"
        else _sqlite_agent_run_event_guard()
        if dialect == "sqlite"
        else ()
    )
    for statement in stmts:
        connection.execute(text(statement))


event.listen(BrainAgentRunEventRow.__table__, "after_create", _install_agent_run_event_guard)


__all__ = [
    "BRAIN_OUTCOMES",
    "TERMINAL_FIELDS",
    "TERMINAL_JSON_FIELDS",
    "TERMINAL_STEP_PREDICATE",
    "BrainAgentRunEventRow",
    "BrainLedgerAnchorRow",
    "BrainLedgerSigningKey",
    "BrainRun",
    "BrainTraceCorrectionRow",
    "BrainTraceEventRow",
]
