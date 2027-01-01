"""The journal writes through, and an interrupted turn leaves evidence.

This is the behaviour that separates the Brain's journal from the agent
runtime's replay log. That log buffers every step in a list and flushes once in
a ``finally``; a process killed mid-run loses the whole trace and strands its
run row at ``running`` with no reaper. CP-04 has to recover from exactly that
situation, so the Brain must not reproduce it.

Every assertion below reads the database back rather than inspecting the
in-memory journal, because "the object thinks it wrote" and "the row exists"
are different claims and only the second one survives a crash.
"""

from __future__ import annotations

import pytest
from app.brain.contracts import (
    BrainOutcome,
    BrainRequest,
    BrainResult,
    DegradationReason,
    FailureKind,
    Principal,
)
from app.brain.journal import (
    STEP_CONTEXT_ASSEMBLED,
    STEP_RUN_CLOSED,
    STEP_RUN_OPENED,
    BrainJournal,
    load_trace,
)
from app.db.brain_models import BrainRun


def _request(request_id: str = "req-1") -> BrainRequest:
    return BrainRequest(
        request_id=request_id,
        principal=Principal(tenant_id="t1", user_id="u1", surface="chat"),
        utterance="what did we decide about the migration?",
        thread_id="thread-1",
    )


def test_open_run_commits_before_any_inference(brain_session_factory):
    journal = BrainJournal("run-1", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)

    with brain_session_factory() as db:
        row = db.get(BrainRun, "run-1")

    assert row is not None, "the run row must exist before the engine is invoked"
    assert row.outcome is None, "an in-flight turn has no outcome yet"
    assert row.finished_at is None
    assert row.brain_name == "Simorgh"


def test_each_step_is_visible_immediately(brain_session_factory):
    """Write-through, asserted between appends rather than after the turn."""

    journal = BrainJournal("run-2", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)

    assert load_trace("run-2", session_factory=brain_session_factory).steps() == (STEP_RUN_OPENED,)

    journal.append(STEP_CONTEXT_ASSEMBLED, {"recalled": 3})

    assert load_trace("run-2", session_factory=brain_session_factory).steps() == (
        STEP_RUN_OPENED,
        STEP_CONTEXT_ASSEMBLED,
    )


def test_an_interrupted_turn_leaves_the_steps_it_reached(brain_session_factory):
    """Simulates the process dying after step 2: no close, no flush, no cleanup.

    The persisted trace must still contain both steps and the run must still be
    discoverable as open. This is the evidence CP-04's reaper will act on.
    """

    journal = BrainJournal("run-3", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    journal.append(STEP_CONTEXT_ASSEMBLED, {"recalled": 1})
    del journal  # nothing else runs — no finally block, no flush

    trace = load_trace("run-3", session_factory=brain_session_factory)
    assert trace.steps() == (STEP_RUN_OPENED, STEP_CONTEXT_ASSEMBLED)

    with brain_session_factory() as db:
        row = db.get(BrainRun, "run-3")
    assert row is not None and row.finished_at is None and row.outcome is None


def test_steps_are_ordered_and_unique(brain_session_factory):
    journal = BrainJournal("run-4", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    for i in range(5):
        journal.append("step", {"i": i})

    trace = load_trace("run-4", session_factory=brain_session_factory)
    indices = [e.step_index for e in trace.events]
    assert indices == sorted(indices) == list(range(len(indices)))
    assert len(set(indices)) == len(indices)


def test_close_run_writes_the_terminal_outcome(brain_session_factory):
    journal = BrainJournal("run-5", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    journal.close_run(
        BrainResult(
            brain_run_id="run-5",
            outcome=BrainOutcome.DEGRADED,
            content="answered",
            degradations=(DegradationReason.MEMORY_WRITE_UNAVAILABLE,),
            recall_count=2,
            elapsed_ms=12.5,
        )
    )

    with brain_session_factory() as db:
        row = db.get(BrainRun, "run-5")

    assert row.outcome == "degraded"
    assert row.degradations == ["memory_write_unavailable"]
    assert row.recall_count == 2
    assert row.finished_at is not None
    assert load_trace("run-5", session_factory=brain_session_factory).steps()[-1] == (
        STEP_RUN_CLOSED
    )


def test_a_failure_is_recorded_as_a_failure(brain_session_factory):
    journal = BrainJournal("run-6", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    journal.close_run(
        BrainResult(
            brain_run_id="run-6",
            outcome=BrainOutcome.FAILED,
            failure_kind=FailureKind.ENGINE_UNREACHABLE,
            failure_detail="transport_error",
        )
    )

    with brain_session_factory() as db:
        row = db.get(BrainRun, "run-6")

    assert row.outcome == "failed"
    assert row.failure_kind == "engine_unreachable"
    assert row.failure_detail == "transport_error"


def test_a_journal_outage_degrades_rather_than_failing_the_turn(brain_session_factory):
    """Storage is down. The turn must survive, and must not pretend it is fine.

    Both halves matter: raising would lose a user's answer to an observability
    problem, and staying quiet would make the trace untrustworthy exactly when
    something is already wrong.
    """

    class BrokenFactory:
        def __call__(self):
            raise RuntimeError("database unavailable")

    journal = BrainJournal("run-7", session_factory=BrokenFactory())
    journal.open_run(_request(), identity_revision=1)  # must not raise

    assert journal.persistence_degraded is True
    assert journal.trace().steps() == (STEP_RUN_OPENED,)


@pytest.mark.parametrize("detail", [{"count": 3}, {"reason": "memory_recall_unavailable"}])
def test_trace_detail_carries_no_prompt_text(brain_session_factory, detail):
    """OWASP A09: the trace records shape and taxonomy, never content.

    A regression that started logging the utterance would put user text in an
    operational table that is not governed as memory.
    """

    journal = BrainJournal("run-8", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    journal.append(STEP_CONTEXT_ASSEMBLED, detail)

    trace = load_trace("run-8", session_factory=brain_session_factory)
    serialised = str([e.detail for e in trace.events])
    assert "what did we decide about the migration?" not in serialised
