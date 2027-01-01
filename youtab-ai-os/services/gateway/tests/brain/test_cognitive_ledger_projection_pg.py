"""Cognitive Ledger projection — proven against real PostgreSQL.

The SQLite twin (``test_cognitive_ledger_projection.py``) locks in the fold's
logic. This file proves the same read/replay/structural-integrity/scope contract
against the *real* Brain schema on PostgreSQL — the backend production runs,
whose triggers refuse a write after closure — so the projection's independently
derived *structural* integrity is shown to agree with what the database itself
enforces, and the query-time tenant/user scoping is proven on real PostgreSQL.
"""

from __future__ import annotations

import os

import pytest
from app.brain.contracts import (
    BrainOutcome,
    BrainRequest,
    BrainResult,
    FailureKind,
    Principal,
)
from app.brain.journal import (
    STEP_CONTEXT_ASSEMBLED,
    STEP_ENGINE_INVOKED,
    STEP_ENGINE_SELECTED,
    STEP_RUN_CLOSED,
    BrainJournal,
    load_trace,
)
from app.brain.ledger import project_run, project_run_scoped, replay
from app.db.brain_models import BrainRun, BrainTraceEventRow
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

_POSTGRES_URL = os.getenv("DATABASE_URL", "")
_IS_POSTGRES = _POSTGRES_URL.startswith(("postgresql://", "postgresql+psycopg2://"))
_SKIP_REASON = "Cognitive Ledger PG proof runs against PostgreSQL in CI."

pytestmark = pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)


def _request(*, tenant="t1", user="u1", surface="chat") -> BrainRequest:
    return BrainRequest(
        request_id="req-led",
        principal=Principal(tenant_id=tenant, user_id=user, surface=surface),
        utterance="ledger on pg",
        thread_id="thread-1",
    )


def _result(run_id: str, outcome: BrainOutcome) -> BrainResult:
    return BrainResult(
        brain_run_id=run_id,
        outcome=outcome,
        content="answered" if outcome is BrainOutcome.COMPLETED else "",
        failure_kind=(FailureKind.ENGINE_UNREACHABLE if outcome is BrainOutcome.FAILED else None),
    )


@pytest.fixture()
def pg_factory():
    engine = create_engine(_POSTGRES_URL, future=True)
    BrainRun.__table__.create(engine, checkfirst=True)
    BrainTraceEventRow.__table__.create(engine, checkfirst=True)
    yield sessionmaker(bind=engine, future=True)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM brain_trace_event WHERE brain_run_id LIKE 'led-%'"))
        conn.execute(text("DELETE FROM brain_run WHERE brain_run_id LIKE 'led-%'"))
    engine.dispose()


def _closed(factory, run_id, *, extra=0, tenant="t1", user="u1"):
    j = BrainJournal(run_id, session_factory=factory)
    j.open_run(_request(tenant=tenant, user=user), identity_revision=1)
    j.append(STEP_CONTEXT_ASSEMBLED, {"n": 1})
    for _ in range(extra):
        j.append(STEP_ENGINE_SELECTED, {})
    j.close_run(_result(run_id, BrainOutcome.COMPLETED))


def test_projection_on_pg_is_terminal_and_integral(pg_factory):
    _closed(pg_factory, "led-ok", extra=2)
    p = project_run("led-ok", session_factory=pg_factory)
    assert p is not None
    assert p.is_terminal is True
    assert p.outcome == "completed"
    assert p.steps[-1] == STEP_RUN_CLOSED
    assert p.structural_integrity.ok is True
    assert p.last_index == p.event_count - 1


def test_replay_determinism_on_pg(pg_factory):
    _closed(pg_factory, "led-det", extra=3)
    events = load_trace("led-det", session_factory=pg_factory).events
    a = replay(events, brain_run_id="led-det", outcome="completed")
    b = replay(events, brain_run_id="led-det", outcome="completed")
    assert a == b


def test_open_run_on_pg_is_not_terminal(pg_factory):
    j = BrainJournal("led-open", session_factory=pg_factory)
    j.open_run(_request(), identity_revision=1)
    j.append(STEP_ENGINE_INVOKED, {})  # interrupted before close
    p = project_run("led-open", session_factory=pg_factory)
    assert p is not None
    assert p.is_terminal is False
    assert p.outcome is None
    assert p.structural_integrity.ok is True


def test_scoped_read_isolation_on_pg(pg_factory):
    _closed(pg_factory, "led-mine", tenant="t1", user="u1")
    assert (
        project_run_scoped("led-mine", tenant_id="t1", user_id="u1", session_factory=pg_factory)
        is not None
    )
    # cross-tenant, cross-user, and unknown all fail closed — same contract as SQLite.
    assert (
        project_run_scoped("led-mine", tenant_id="t2", user_id="u1", session_factory=pg_factory)
        is None
    )
    assert (
        project_run_scoped("led-mine", tenant_id="t1", user_id="u2", session_factory=pg_factory)
        is None
    )
    assert (
        project_run_scoped("led-ghost", tenant_id="t1", user_id="u1", session_factory=pg_factory)
        is None
    )


def test_scoped_miss_never_loads_the_trace_on_pg(pg_factory, monkeypatch):
    _closed(pg_factory, "led-notrace", tenant="t1", user="u1")
    calls: list[str] = []
    import app.brain.ledger as led

    real = led.load_trace
    monkeypatch.setattr(
        "app.brain.ledger.load_trace",
        lambda run_id, *, session_factory: (
            calls.append(run_id),
            real(run_id, session_factory=session_factory),
        )[1],
    )
    assert (
        project_run_scoped("led-notrace", tenant_id="t2", user_id="u1", session_factory=pg_factory)
        is None
    )
    assert calls == []  # ownership refused at query time, before any trace load


def test_scoped_malformed_id_fails_closed_on_pg(pg_factory):
    _closed(pg_factory, "led-guess", tenant="t1", user="u1")
    for bad in ("'; DROP TABLE brain_run;--", "led-guess ", "LED-GUESS", ""):
        assert (
            project_run_scoped(bad, tenant_id="t1", user_id="u1", session_factory=pg_factory)
            is None
        )


def test_projection_agrees_with_db_terminal_immutability(pg_factory):
    """The projection's ``terminal_is_last`` matches what the DB trigger enforces.

    The journal's PostgreSQL trigger refuses an ordinary step inserted after a
    run is terminal. We attempt exactly that raw insert, assert the database
    rejects it, and confirm the projection of the (still-valid) run agrees that
    the terminal event is last — the independent check and the enforced
    invariant reach the same verdict.
    """

    _closed(pg_factory, "led-imm", extra=1)
    with pg_factory() as db, pytest.raises(Exception):  # noqa: B017 — trigger refusal
        db.execute(
            text(
                "INSERT INTO brain_trace_event "
                "(brain_run_id, step_index, step, detail, occurred_at) "
                "VALUES ('led-imm', 99, :step, '{}', now())"
            ),
            {"step": STEP_ENGINE_INVOKED},
        )
        db.commit()

    p = project_run("led-imm", session_factory=pg_factory)
    assert p is not None
    assert p.structural_integrity.terminal_is_last is True
    assert p.structural_integrity.ok is True
