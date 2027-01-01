"""Cognitive Ledger projection — read/replay/integrity/scope contract.

The projection is a read-only fold over the rows :mod:`app.brain.journal`
already commits. These tests build runs through the *real* journal write path
(so we project genuine committed rows, not hand-built objects) and assert the
properties the V2 ledger slice claims:

* deterministic replay (same events → equal projection, no wall-clock content);
* **structural** integrity derived from the data itself (NOT tamper evidence —
  the mutation-boundary test documents that a content edit with preserved
  indices is not detectable here);
* honest open-vs-terminal reporting;
* fail-closed tenant/user scoping (ND-09), enforced at query time and never
  loading a trace on a scoped miss.

Backed by the real-SQLite ``brain_session_factory`` fixture; the PG twin lives
in ``test_cognitive_ledger_projection_pg.py``.
"""

from __future__ import annotations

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
    STEP_RUN_OPENED,
    BrainJournal,
    load_trace,
)
from app.brain.ledger import (
    TERMINAL_STEP,
    project_run,
    project_run_scoped,
    replay,
)


def _request(*, tenant="t1", user="u1", surface="chat") -> BrainRequest:
    return BrainRequest(
        request_id="req-1",
        principal=Principal(tenant_id=tenant, user_id=user, surface=surface),
        utterance="hello brain",
        thread_id="thread-1",
    )


def _result(run_id: str, outcome: BrainOutcome = BrainOutcome.COMPLETED) -> BrainResult:
    return BrainResult(
        brain_run_id=run_id,
        outcome=outcome,
        content="answered" if outcome is BrainOutcome.COMPLETED else "",
        failure_kind=(FailureKind.ENGINE_UNREACHABLE if outcome is BrainOutcome.FAILED else None),
    )


def _open_run(factory, run_id, *, tenant="t1", user="u1", surface="chat") -> BrainJournal:
    j = BrainJournal(run_id, session_factory=factory)
    j.open_run(_request(tenant=tenant, user=user, surface=surface), identity_revision=1)
    return j


def _closed_run(factory, run_id, *, extra_steps=0, outcome=BrainOutcome.COMPLETED):
    j = _open_run(factory, run_id)
    j.append(STEP_CONTEXT_ASSEMBLED, {"n": 1})
    for _ in range(extra_steps):
        j.append(STEP_ENGINE_SELECTED, {})
    j.close_run(_result(run_id, outcome))
    return j


# -- replay determinism -----------------------------------------------------


def test_replay_is_deterministic_and_clock_free(brain_session_factory):
    _closed_run(brain_session_factory, "run-det", extra_steps=2)
    events = load_trace("run-det", session_factory=brain_session_factory).events

    a = replay(events, brain_run_id="run-det", outcome="completed")
    b = replay(events, brain_run_id="run-det", outcome="completed")

    # Equal by value across two independent folds — the determinism the
    # downstream V2 primitives rely on. (occurred_at differs per row but must
    # not enter the projection value.)
    assert a == b
    assert a.steps == b.steps
    assert a.structural_integrity == b.structural_integrity


def test_project_run_matches_a_manual_replay(brain_session_factory):
    _closed_run(brain_session_factory, "run-eq", extra_steps=1)
    events = load_trace("run-eq", session_factory=brain_session_factory).events

    from_db = project_run("run-eq", session_factory=brain_session_factory)
    manual = replay(
        events,
        brain_run_id="run-eq",
        tenant_id=from_db.tenant_id,
        user_id=from_db.user_id,
        surface=from_db.surface,
        outcome=from_db.outcome,
    )
    assert from_db == manual


# -- projection shape -------------------------------------------------------


def test_terminal_run_projection_shape(brain_session_factory):
    _closed_run(brain_session_factory, "run-shape", extra_steps=0)
    p = project_run("run-shape", session_factory=brain_session_factory)

    assert p is not None
    assert p.brain_run_id == "run-shape"
    assert p.tenant_id == "t1" and p.user_id == "u1" and p.surface == "chat"
    assert p.outcome == "completed"
    assert p.is_terminal is True
    # run_opened, context_assembled, run_closed
    assert p.steps[0] == STEP_RUN_OPENED
    assert p.steps[-1] == STEP_RUN_CLOSED
    assert p.step_counts[TERMINAL_STEP] == 1
    assert p.first_index == 0
    assert p.last_index == p.event_count - 1
    assert p.structural_integrity.ok is True


def test_step_counts_are_a_per_kind_projection(brain_session_factory):
    _closed_run(brain_session_factory, "run-counts", extra_steps=3)
    p = project_run("run-counts", session_factory=brain_session_factory)
    # three engine_selected appends plus the single context/opened/closed spine
    assert p.step_counts[STEP_ENGINE_SELECTED] == 3
    assert p.step_counts[STEP_RUN_OPENED] == 1
    assert sum(p.step_counts.values()) == p.event_count


# -- open (interrupted) run -------------------------------------------------


def test_open_run_is_not_terminal_and_integrity_still_holds(brain_session_factory):
    j = _open_run(brain_session_factory, "run-open")
    j.append(STEP_CONTEXT_ASSEMBLED, {})
    j.append(STEP_ENGINE_INVOKED, {})  # crashed before close_run

    p = project_run("run-open", session_factory=brain_session_factory)
    assert p is not None
    assert p.is_terminal is False
    assert p.outcome is None
    assert TERMINAL_STEP not in p.steps
    # An interrupted run is still append-only-valid: contiguous, no terminal,
    # and open-outcome agrees with the absent terminal event.
    assert p.structural_integrity.ok is True
    assert p.structural_integrity.single_terminal is True
    assert p.structural_integrity.terminal_agrees_with_outcome is True


# -- integrity derivation (independent of DB triggers) ----------------------


def test_integrity_flags_a_gap_in_indices():
    from app.brain.contracts import BrainTraceEvent

    gapped = [
        BrainTraceEvent(step_index=0, step=STEP_RUN_OPENED, detail={}),
        BrainTraceEvent(step_index=2, step=STEP_RUN_CLOSED, detail={}),  # missing 1
    ]
    p = replay(gapped, brain_run_id="run-gap", outcome="completed")
    assert p.structural_integrity.contiguous_from_zero is False
    assert p.structural_integrity.ok is False


def test_integrity_flags_a_step_after_terminal():
    from app.brain.contracts import BrainTraceEvent

    after = [
        BrainTraceEvent(step_index=0, step=STEP_RUN_OPENED, detail={}),
        BrainTraceEvent(step_index=1, step=STEP_RUN_CLOSED, detail={}),
        BrainTraceEvent(step_index=2, step=STEP_ENGINE_INVOKED, detail={}),
    ]
    p = replay(after, brain_run_id="run-after", outcome="completed")
    assert p.structural_integrity.terminal_is_last is False
    assert p.structural_integrity.ok is False


def test_integrity_flags_two_terminal_events():
    from app.brain.contracts import BrainTraceEvent

    doubled = [
        BrainTraceEvent(step_index=0, step=STEP_RUN_OPENED, detail={}),
        BrainTraceEvent(step_index=1, step=STEP_RUN_CLOSED, detail={}),
        BrainTraceEvent(step_index=2, step=STEP_RUN_CLOSED, detail={}),
    ]
    p = replay(doubled, brain_run_id="run-dbl", outcome="completed")
    assert p.structural_integrity.single_terminal is False
    assert p.structural_integrity.ok is False


def test_integrity_flags_terminal_without_outcome():
    from app.brain.contracts import BrainTraceEvent

    events = [
        BrainTraceEvent(step_index=0, step=STEP_RUN_OPENED, detail={}),
        BrainTraceEvent(step_index=1, step=STEP_RUN_CLOSED, detail={}),
    ]
    # Terminal event present but run row has no outcome — a half-closed state.
    p = replay(events, brain_run_id="run-half", outcome=None)
    assert p.structural_integrity.terminal_agrees_with_outcome is False
    assert p.structural_integrity.ok is False


# -- fail-closed scoping (ND-09) --------------------------------------------


def test_unknown_run_is_none_not_an_empty_projection(brain_session_factory):
    assert project_run("does-not-exist", session_factory=brain_session_factory) is None


def test_scoped_read_returns_own_run(brain_session_factory):
    _closed_run(brain_session_factory, "run-mine")
    p = project_run_scoped(
        "run-mine", tenant_id="t1", user_id="u1", session_factory=brain_session_factory
    )
    assert p is not None and p.brain_run_id == "run-mine"


def test_scoped_read_refuses_cross_tenant(brain_session_factory):
    _closed_run(brain_session_factory, "run-theirs")  # owned by t1/u1
    # A different tenant with a valid-looking id gets nothing back.
    assert (
        project_run_scoped(
            "run-theirs",
            tenant_id="t2",
            user_id="u1",
            session_factory=brain_session_factory,
        )
        is None
    )


def test_scoped_read_refuses_cross_user_same_tenant(brain_session_factory):
    _closed_run(brain_session_factory, "run-user")  # owned by t1/u1
    assert (
        project_run_scoped(
            "run-user",
            tenant_id="t1",
            user_id="u2",
            session_factory=brain_session_factory,
        )
        is None
    )


def test_scoped_read_of_unknown_run_is_none(brain_session_factory):
    assert (
        project_run_scoped(
            "no-such-run",
            tenant_id="t1",
            user_id="u1",
            session_factory=brain_session_factory,
        )
        is None
    )


def test_scoped_read_of_malformed_id_fails_closed(brain_session_factory):
    _closed_run(brain_session_factory, "run-guess")  # owned by t1/u1
    # A guessed/malformed id, and a right-id-wrong-owner, both return None —
    # never an exception, never another principal's projection.
    for bad in ("'; DROP TABLE brain_run;--", "run-guess ", "RUN-GUESS", ""):
        assert (
            project_run_scoped(
                bad, tenant_id="t1", user_id="u1", session_factory=brain_session_factory
            )
            is None
        )


def _spy_factory(brain_session_factory, calls):
    """Wrap ``load_trace`` in the ledger module so a test can prove it is not
    called when scoped ownership fails, and no event payload is materialised."""

    import app.brain.ledger as led

    real = led.load_trace

    def counting_load_trace(run_id, *, session_factory):
        calls.append(run_id)
        return real(run_id, session_factory=session_factory)

    return counting_load_trace


def test_scoped_miss_never_loads_the_trace(brain_session_factory, monkeypatch):
    _closed_run(brain_session_factory, "run-notrace")  # owned by t1/u1
    calls: list[str] = []
    monkeypatch.setattr("app.brain.ledger.load_trace", _spy_factory(brain_session_factory, calls))

    # Cross-tenant, cross-user, and unknown must all refuse *before* any trace
    # load — no unauthorized event payload is ever read or materialised.
    assert (
        project_run_scoped(
            "run-notrace", tenant_id="t2", user_id="u1", session_factory=brain_session_factory
        )
        is None
    )
    assert (
        project_run_scoped(
            "run-notrace", tenant_id="t1", user_id="u2", session_factory=brain_session_factory
        )
        is None
    )
    assert (
        project_run_scoped(
            "ghost", tenant_id="t1", user_id="u1", session_factory=brain_session_factory
        )
        is None
    )
    assert calls == []  # the trace loader was never reached on a scoped miss


def test_scoped_hit_loads_the_trace_exactly_once(brain_session_factory, monkeypatch):
    _closed_run(brain_session_factory, "run-hit")  # owned by t1/u1
    calls: list[str] = []
    monkeypatch.setattr("app.brain.ledger.load_trace", _spy_factory(brain_session_factory, calls))
    p = project_run_scoped(
        "run-hit", tenant_id="t1", user_id="u1", session_factory=brain_session_factory
    )
    assert p is not None
    assert calls == ["run-hit"]  # loaded only after ownership was proven


# -- integrity is STRUCTURAL only, not tamper evidence ----------------------


def test_content_mutation_is_structural_blind_but_now_write_side_hardened(brain_session_factory):
    """The *structural* projection still cannot see an in-place content edit —
    ``structural_integrity`` is about shape, not tamper evidence. What changed
    with the write-side slice is that the edit is now (a) refused in place by the
    ``trg_brain_trace_row_is_immutable`` trigger and (b) *detected* by the
    cryptographic chain verifier if it is forced past the trigger. This test
    documents the boundary the structural projection keeps, and confirms the
    write-side closes it — see ``tests/brain/test_brain_hash_chain.py`` for the
    full adversarial matrix.
    """

    import pytest
    from app.brain.ledger_hashchain import verify_hash_chain
    from sqlalchemy import text

    _closed_run(brain_session_factory, "run-tamper", extra_steps=1)
    before = project_run("run-tamper", session_factory=brain_session_factory)
    assert before.structural_integrity.ok is True

    # (a) In place, the trigger now refuses the edit outright.
    with brain_session_factory() as db, pytest.raises(Exception):  # noqa: B017
        db.execute(
            text(
                "UPDATE brain_trace_event SET detail=:d "
                "WHERE brain_run_id='run-tamper' AND step_index=1"
            ),
            {"d": '{"tampered": true}'},
        )
        db.commit()

    # (b) Force it past the trigger; the STRUCTURAL projection still cannot see
    # it (shape unchanged) — but the crypto verifier does.
    with brain_session_factory() as db:
        db.execute(text("DROP TRIGGER IF EXISTS trg_brain_trace_row_is_immutable"))
        db.commit()
    with brain_session_factory() as db:
        db.execute(
            text(
                "UPDATE brain_trace_event SET detail=:d "
                "WHERE brain_run_id='run-tamper' AND step_index=1"
            ),
            {"d": '{"tampered": true}'},
        )
        db.commit()

    after = project_run("run-tamper", session_factory=brain_session_factory)
    assert after.structural_integrity.ok is True  # structure is blind, by design
    assert after.steps == before.steps
    # The crypto chain is NOT blind — the write-side gap is closed.
    assert verify_hash_chain("run-tamper", session_factory=brain_session_factory).intact is False
