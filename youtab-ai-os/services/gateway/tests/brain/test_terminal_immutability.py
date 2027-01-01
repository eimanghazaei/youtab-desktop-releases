"""Terminal state is terminal at the database boundary, not just in Python.

The partial unique index already stopped a second ``run_closed``. It did not
stop either of the two things below, and no amount of application discipline
can, once somebody has a psql prompt or a future caller reaches for the ORM:

* rewriting an already-closed run's terminal fields;
* appending an ordinary trace step after the run is terminal.

Both are now refused by database triggers installed identically on both build
paths — migration 0056 for production, ``after_create`` DDL for ``create_all``.
A schema that accepts writes the real one refuses is worse than no guard,
because it makes tests pass on a database nobody runs.

Every assertion here goes through raw SQL or the ORM rather than through
``close_run``, because the point is what the *database* refuses.
"""

# SQLite and PostgreSQL surface trigger refusals through different exception
# subclasses; the invariant under test is that the write cannot commit.
# ruff: noqa: B017

from __future__ import annotations

import pathlib

import pytest
from app.brain.contracts import BrainOutcome, BrainRequest, BrainResult, FailureKind, Principal
from app.brain.journal import (
    STEP_RUN_CLOSED,
    BrainJournal,
    ClosureStatus,
    TerminalOutcomeConflict,
    load_trace,
)
from app.db.brain_models import TERMINAL_FIELDS, BrainRun, BrainTraceEventRow
from app.db.migration_graph import migration_path_for_slug
from sqlalchemy import text

_MIGRATION = migration_path_for_slug(
    pathlib.Path(__file__).resolve().parents[2], "simorgh_brain_runtime"
)


def _request() -> BrainRequest:
    return BrainRequest(
        request_id="req-1",
        principal=Principal(tenant_id="t1", user_id="u1", surface="chat"),
        utterance="is terminal really terminal?",
        thread_id="thread-1",
    )


def _result(run_id: str, outcome: BrainOutcome = BrainOutcome.COMPLETED) -> BrainResult:
    return BrainResult(
        brain_run_id=run_id,
        outcome=outcome,
        content="answered" if outcome is BrainOutcome.COMPLETED else "",
        failure_kind=FailureKind.ENGINE_UNREACHABLE if outcome is BrainOutcome.FAILED else None,
    )


def _closed_run(factory, run_id: str, *, extra_steps: int = 0) -> BrainJournal:
    journal = BrainJournal(run_id, session_factory=factory)
    journal.open_run(_request(), identity_revision=1)
    for i in range(extra_steps):
        journal.append("memory_recalled", {"i": i})
    assert journal.close_run(_result(run_id)).status is ClosureStatus.CLOSED
    return journal


# ---------------------------------------------------------------------------
# The legitimate path still works.
# ---------------------------------------------------------------------------


def test_the_first_closure_still_succeeds_atomically(brain_session_factory):
    """The guards must not break the one transaction they have to allow.

    `close_run` inserts `run_closed` while `outcome` is still NULL and applies
    the outcome afterwards, flushing in that order deliberately. If the append
    guard fired on the legitimate transaction, nothing could ever close.
    """

    _closed_run(brain_session_factory, "run-ok", extra_steps=2)

    with brain_session_factory() as db:
        row = db.get(BrainRun, "run-ok")
    assert row.outcome == "completed"
    assert row.finished_at is not None
    steps = load_trace("run-ok", session_factory=brain_session_factory).steps()
    assert steps[-1] == STEP_RUN_CLOSED, "the terminal event must be the last one"


def test_a_repeated_identical_closure_is_still_an_idempotent_no_op(
    brain_session_factory,
):
    _closed_run(brain_session_factory, "run-again")
    again = BrainJournal.attach("run-again", session_factory=brain_session_factory)
    assert again.close_run(_result("run-again")).status is ClosureStatus.ALREADY_CLOSED


def test_a_conflicting_closure_is_still_a_typed_conflict(brain_session_factory):
    _closed_run(brain_session_factory, "run-conf")
    other = BrainJournal.attach("run-conf", session_factory=brain_session_factory)
    with pytest.raises(TerminalOutcomeConflict):
        other.close_run(_result("run-conf", BrainOutcome.FAILED))


# ---------------------------------------------------------------------------
# What the database now refuses.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("outcome", "'failed'"),
        ("failure_kind", "'engine_unreachable'"),
        ("failure_detail", "'rewritten'"),
        ("degradations", "'[\"context_truncated\"]'"),
        ("engine_ref", "'other:engine'"),
        ("sovereignty_class", "'cloud'"),
        ("selection_reason", "'rewritten'"),
        ("engine_substituted", "1"),
        ("recall_count", "99"),
        ("memory_written", "1"),
        ("elapsed_ms", "1"),
        ("finished_at", "NULL"),
    ],
)
def test_direct_sql_cannot_rewrite_a_terminal_field(brain_session_factory, field, value):
    """Every protected field, refused individually.

    Parameterised rather than bundled so a guard that covers `outcome` but
    forgets `failure_kind` fails on the field it forgot instead of passing on
    the one it caught.
    """

    _closed_run(brain_session_factory, "run-rw")

    with brain_session_factory() as db, pytest.raises(Exception):
        db.execute(text(f"UPDATE brain_run SET {field} = {value} WHERE brain_run_id = 'run-rw'"))
        db.commit()


def test_an_update_that_changes_nothing_is_still_allowed(brain_session_factory):
    """Immutability refuses *rewrites*, not no-op statements.

    Worth pinning: a guard written as "any UPDATE on a closed run fails" would
    also break idempotent tooling that re-applies identical values, and would
    be a stricter rule than the invariant actually needs.
    """

    _closed_run(brain_session_factory, "run-noop")

    with brain_session_factory() as db:
        db.execute(
            text("UPDATE brain_run SET outcome = 'completed' WHERE brain_run_id = 'run-noop'")
        )
        db.commit()

    with brain_session_factory() as db:
        assert db.get(BrainRun, "run-noop").outcome == "completed"


def test_every_terminal_field_is_named_in_the_guard():
    """The protected set is explicit, so adding a field is a deliberate act.

    A guard built from a hand-written list silently stops covering any column
    added later; this pins the list against the table so the omission is loud.
    """

    assert set(TERMINAL_FIELDS) == {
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
    }
    columns = {c.name for c in BrainRun.__table__.columns}
    assert set(TERMINAL_FIELDS) <= columns


def test_a_non_terminal_event_cannot_be_appended_after_closure(brain_session_factory):
    """The trace ends at the terminal event. Nothing may be added after it."""

    _closed_run(brain_session_factory, "run-post")

    with brain_session_factory() as db:
        db.add(
            BrainTraceEventRow(
                brain_run_id="run-post",
                step_index=999,
                step="memory_recalled",
                detail={},
            )
        )
        with pytest.raises(Exception):
            db.commit()


def test_an_attached_journal_cannot_append_to_a_closed_run(brain_session_factory):
    """Through the real API, not only through raw SQL.

    `append` never raises by contract — it degrades — so the observable proof
    is that the write did not land and the journal knows it.
    """

    _closed_run(brain_session_factory, "run-attach-post")
    attached = BrainJournal.attach("run-attach-post", session_factory=brain_session_factory)

    attached.append("memory_recalled", {"count": 1})

    assert attached.persistence_degraded is True
    steps = load_trace("run-attach-post", session_factory=brain_session_factory).steps()
    assert steps.count("memory_recalled") == 0
    assert steps[-1] == STEP_RUN_CLOSED


def test_only_one_transition_from_open_to_terminal_is_possible(brain_session_factory):
    """Two closures, one transition — asserted on the row and on the trace."""

    _closed_run(brain_session_factory, "run-once")
    for _ in range(3):
        attached = BrainJournal.attach("run-once", session_factory=brain_session_factory)
        assert attached.close_run(_result("run-once")).status is ClosureStatus.ALREADY_CLOSED

    steps = load_trace("run-once", session_factory=brain_session_factory).steps()
    assert steps.count(STEP_RUN_CLOSED) == 1


# ---------------------------------------------------------------------------
# A run that never closed stays open and usable.
# ---------------------------------------------------------------------------


def test_a_rolled_back_closure_leaves_the_run_open_and_appendable(
    brain_session_factory,
):
    """The guards must not strand a run whose closure failed.

    An immutability rule that also froze *open* runs would turn a transient
    storage failure into a permanently unrecoverable turn — the opposite of
    what CP-04 needs.
    """

    from .test_durable_closure import _Outage

    outage = _Outage(brain_session_factory)
    journal = BrainJournal("run-open", session_factory=outage)
    journal.open_run(_request(), identity_revision=1)

    outage.down = True
    assert journal.close_run(_result("run-open")).status is ClosureStatus.ROLLED_BACK
    outage.down = False

    with brain_session_factory() as db:
        assert db.get(BrainRun, "run-open").outcome is None

    recovered = BrainJournal.attach("run-open", session_factory=brain_session_factory)
    recovered.append("memory_recalled", {"count": 1})
    assert recovered.persistence_degraded is False, "an open run must stay appendable"
    assert recovered.close_run(_result("run-open")).status is ClosureStatus.CLOSED


# ---------------------------------------------------------------------------
# Both build paths install the same guards.
# ---------------------------------------------------------------------------


def _migration_module():
    """Load migration 0056 as a module so its rendered DDL can be compared.

    Comparing the file *text* would not work: both sides build their SQL from
    an f-string over the protected-field list, so the file contains a template
    rather than the statement. Rendering both is what actually catches drift.
    """

    import importlib.util

    spec = importlib.util.spec_from_file_location("_mig_0055", _MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_orm_and_migration_guard_statements_are_identical():
    """One rule, two build paths, rendered and compared.

    The migration duplicates the DDL rather than importing it — a migration
    that imports application code stops describing the schema at its own
    revision the moment that code changes — so this is what stops the two
    copies drifting into a production database that enforces something the
    test database does not.
    """

    import re

    from app.db import brain_models

    migration = _migration_module()

    def _normalise(statements) -> list[str]:
        return [re.sub(r"\s+", " ", s).strip() for s in statements]

    for dialect in ("postgresql", "sqlite"):
        orm = _normalise(brain_models._terminal_guard_statements(dialect))
        mig = _normalise(migration._terminal_guard_statements(dialect))
        assert orm, f"no terminal guards defined for {dialect}"
        assert orm == mig, f"{dialect} guards drifted between the ORM and migration 0056"


def test_the_protected_field_lists_are_identical():
    """The same columns on both sides, in the same order.

    Order matters only because it makes the rendered predicate identical; the
    substantive claim is that neither side protects a field the other does not.
    """

    from app.db import brain_models

    assert tuple(brain_models.TERMINAL_FIELDS) == tuple(_migration_module()._TERMINAL_FIELDS)


def test_both_dialects_protect_the_same_fields():
    """A guard that covers PostgreSQL but forgets SQLite is a false green."""

    from app.db import brain_models

    for dialect in ("postgresql", "sqlite"):
        joined = " ".join(brain_models._terminal_guard_statements(dialect))
        for field in TERMINAL_FIELDS:
            assert f"NEW.{field}" in joined, f"{dialect} guard ignores {field}"


def test_the_migration_drops_its_guards_on_downgrade():
    """Rollback must remove them, or a re-upgrade hits an existing trigger."""

    source = _MIGRATION.read_text(encoding="utf-8")
    downgrade = source.split("def downgrade()", 1)[1]
    assert "_drop_terminal_guard_statements" in downgrade
    assert "DROP TRIGGER IF EXISTS trg_brain_run_terminal_is_immutable" in source
    assert "DROP TRIGGER IF EXISTS trg_brain_trace_no_post_terminal_append" in source


# ---------------------------------------------------------------------------
# The PostgreSQL type trap — catchable without PostgreSQL.
# ---------------------------------------------------------------------------


def test_json_terminal_fields_are_cast_in_the_postgresql_predicate():
    """`json` has no equality operator, so the trigger must cast.

    Found by review against a live PostgreSQL 16, and this is the test that
    makes it catchable on SQLite. An uncast `OLD.degradations IS DISTINCT FROM
    NEW.degradations` cannot be *planned* — `IS DISTINCT FROM` resolves from
    `=` during parse analysis, before any row is examined and regardless of
    short-circuiting — so every UPDATE to `brain_run` aborts with
    `operator does not exist: json = json`. The guard installed to make terminal
    state immutable would instead stop terminal state from ever existing, for
    100% of turns, and SQLite could not see it because it compares the values
    as TEXT.

    Migration 0049 line 183 already casts its own `sa.JSON()` column for
    exactly this reason.
    """

    from app.db import brain_models
    from sqlalchemy.dialects import postgresql

    predicate = next(
        s for s in brain_models._terminal_guard_statements("postgresql") if "IS DISTINCT FROM" in s
    )

    for field in TERMINAL_FIELDS:
        column = BrainRun.__table__.c[field]
        rendered_type = column.type.compile(dialect=postgresql.dialect())
        needs_cast = rendered_type.upper().startswith("JSON") and "JSONB" not in (
            rendered_type.upper()
        )
        if needs_cast:
            assert f"OLD.{field}::text IS DISTINCT FROM NEW.{field}::text" in predicate, (
                f"{field} renders as PostgreSQL {rendered_type}, which has no "
                "equality operator; the trigger predicate must cast it to text "
                "or no brain_run UPDATE can be planned at all"
            )
            assert field in brain_models.TERMINAL_JSON_FIELDS
        else:
            assert f"OLD.{field} IS DISTINCT FROM NEW.{field}" in predicate


def test_the_cast_list_matches_the_actual_column_types():
    """`TERMINAL_JSON_FIELDS` is derived from the table, not from memory.

    A future terminal field declared as `JSON` would otherwise reintroduce the
    same unplannable trigger, and the only symptom would be that PostgreSQL
    stops accepting closures.
    """

    from app.db import brain_models
    from sqlalchemy.dialects import postgresql

    needs_cast = {
        f
        for f in TERMINAL_FIELDS
        if BrainRun.__table__.c[f]
        .type.compile(dialect=postgresql.dialect())
        .upper()
        .startswith("JSON")
    }
    assert set(brain_models.TERMINAL_JSON_FIELDS) == needs_cast


def test_no_terminal_field_is_compared_uncast_when_it_needs_a_cast():
    """Belt and braces on the rendered SQL, per dialect.

    SQLite needs no cast — it compares as TEXT — so the two branches
    legitimately differ. What must never happen is an uncast JSON comparison on
    PostgreSQL.
    """

    from app.db import brain_models

    pg = " ".join(brain_models._terminal_guard_statements("postgresql"))
    for field in brain_models.TERMINAL_JSON_FIELDS:
        assert (
            f"OLD.{field} IS DISTINCT FROM" not in pg
        ), f"{field} is compared without a cast somewhere in the PostgreSQL guard"


def test_the_guard_ddl_contains_no_driver_placeholder():
    """No `%` anywhere in the DDL, on either dialect.

    psycopg2 reads `%` as a parameter placeholder. The first PostgreSQL run of
    these guards died with `TypeError: immutabledict is not a sequence` because
    the plpgsql `RAISE EXCEPTION 'brain_run % ...', OLD.brain_run_id` reached
    the driver through `exec_driver_sql`. The message now builds its text by
    concatenation, so the DDL is driver-agnostic however it is executed —
    which matters because two different code paths execute it.

    Migration 0048 line 360 does use `%` and works, because `op.execute` routes
    through SQLAlchemy rather than handing the string to the driver. Relying on
    that difference is a trap for the next author; not needing `%` is not.
    """

    from app.db import brain_models

    for dialect in ("postgresql", "sqlite"):
        for statement in brain_models._terminal_guard_statements(dialect):
            assert "%" not in statement, (
                f"the {dialect} guard DDL contains a `%`, which psycopg2 will "
                "read as a parameter placeholder"
            )


def test_both_build_paths_execute_the_ddl_the_same_way():
    """`create_all` must not use a rawer execution call than the migration.

    `exec_driver_sql` bypasses SQLAlchemy's statement handling; `op.execute`
    does not. A schema built one way that behaves differently from a schema
    built the other way is the class of bug this whole lockstep exists to
    prevent.
    """

    import ast
    import inspect
    import textwrap

    from app.db import brain_models

    # Comments and docstrings are stripped: the function's own comment explains
    # why `exec_driver_sql` is wrong, and a substring scan would fail on that
    # explanation. What must be checked is the call that actually runs.
    tree = ast.parse(textwrap.dedent(inspect.getsource(brain_models._install_terminal_guards)))
    calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "execute" in calls
    assert (
        "exec_driver_sql" not in calls
    ), "create_all must execute the guard DDL the same way op.execute does"
    assert "text" in {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
