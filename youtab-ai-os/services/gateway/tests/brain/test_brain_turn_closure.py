"""No catchable exception may leave a Brain run open (ADR-0038 §7).

CP-04 owns recovery from process death, SIGKILL and container termination —
failures where nothing in this process gets to run. Everything the application
*can* catch is CP-01's problem, and the first cut of CP-01 left an open
``brain_run`` whenever an ordinary ``HTTPException`` fired between opening the
turn and starting the stream: a 404 for an unknown thread, a 409 for an
ownership conflict, a 501 for an unregistered executor.

Every case below reads the persisted rows back rather than trusting the
in-memory object, because "the turn believes it closed" and "the row has a
terminal outcome" are different claims, and only the second one survives.
"""

from __future__ import annotations

import asyncio

import pytest
from app.brain.contracts import (
    BrainDecision,
    BrainOutcome,
    BrainRequest,
    FailureKind,
    Principal,
)
from app.brain.errors import EngineNotExecutable, EngineUnreachable
from app.brain.journal import BrainJournal, load_trace
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain, classify_exception
from app.db.brain_models import BrainRun
from fastapi import HTTPException


def _request() -> BrainRequest:
    return BrainRequest(
        request_id="req-1",
        principal=Principal(tenant_id="t1", user_id="u1", surface="chat"),
        utterance="does this turn close?",
        thread_id="thread-1",
    )


def _brain(fake_bus, brain_session_factory) -> SimorghBrain:
    return SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=brain_session_factory),
    )


def _row(brain_session_factory, run_id: str) -> BrainRun:
    with brain_session_factory() as db:
        row = db.get(BrainRun, run_id)
        assert row is not None, "the run row must exist"
        return row


def _assert_closed(brain_session_factory, run_id: str, outcome: str, kind: str | None):
    row = _row(brain_session_factory, run_id)
    assert row.outcome == outcome
    assert row.finished_at is not None, "a closed turn has a finish time"
    if kind is not None:
        assert row.failure_kind == kind


# ---------------------------------------------------------------------------
# Classification is total.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "outcome", "kind"),
    [
        (
            HTTPException(status_code=404, detail="thread_not_found"),
            BrainOutcome.REFUSED,
            FailureKind.REQUEST_REJECTED,
        ),
        (
            HTTPException(status_code=409, detail="thread_owner_not_established"),
            BrainOutcome.REFUSED,
            FailureKind.REQUEST_REJECTED,
        ),
        (
            HTTPException(status_code=409, detail="thread_not_writable"),
            BrainOutcome.REFUSED,
            FailureKind.REQUEST_REJECTED,
        ),
        (
            HTTPException(status_code=501, detail="executor_not_registered"),
            BrainOutcome.FAILED,
            FailureKind.ENGINE_NOT_EXECUTABLE,
        ),
        (
            HTTPException(status_code=500, detail="boom"),
            BrainOutcome.FAILED,
            FailureKind.INTERNAL_ERROR,
        ),
        (asyncio.CancelledError(), BrainOutcome.FAILED, FailureKind.CLIENT_DISCONNECTED),
        (GeneratorExit(), BrainOutcome.FAILED, FailureKind.CLIENT_DISCONNECTED),
        (EngineUnreachable("transport_error"), BrainOutcome.FAILED, FailureKind.ENGINE_UNREACHABLE),
        (
            EngineNotExecutable("no real engine"),
            BrainOutcome.FAILED,
            FailureKind.ENGINE_NOT_EXECUTABLE,
        ),
        (ValueError("something nobody predicted"), BrainOutcome.FAILED, FailureKind.INTERNAL_ERROR),
    ],
)
def test_every_exception_maps_to_a_terminal_state(exc, outcome, kind):
    """Total by construction: an unrecognised exception still gets a state.

    A turn that ends without a named outcome is indistinguishable from one
    still running, which is what makes an orphan expensive to reason about.
    """

    mapped_outcome, mapped_kind, detail = classify_exception(exc)
    assert mapped_outcome is outcome
    assert mapped_kind is kind
    assert detail, "a classified failure always carries a detail token"


def test_classification_detail_carries_a_slug_not_user_content():
    """OWASP A09: `detail` on these HTTPExceptions is a handler-chosen slug."""

    _, _, detail = classify_exception(HTTPException(status_code=404, detail="thread_not_found"))
    assert detail == "404:thread_not_found"


# ---------------------------------------------------------------------------
# The setup guard closes on every raising path.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "outcome", "kind"),
    [
        (HTTPException(status_code=404, detail="thread_not_found"), "refused", "request_rejected"),
        (
            HTTPException(status_code=409, detail="thread_owner_not_established"),
            "refused",
            "request_rejected",
        ),
        (
            HTTPException(status_code=501, detail="executor_not_registered"),
            "failed",
            "engine_not_executable",
        ),
        (RuntimeError("unexpected"), "failed", "internal_error"),
    ],
)
async def test_guarded_setup_closes_the_run_and_reraises(
    fake_bus, brain_session_factory, exc, outcome, kind
):
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())

    with pytest.raises(type(exc)):
        async with turn.guarded_setup():
            raise exc

    _assert_closed(brain_session_factory, turn.brain_run_id, outcome, kind)


async def test_guarded_setup_does_not_close_on_a_clean_exit(fake_bus, brain_session_factory):
    """A streaming surface returns while its turn is still live.

    Closing here would terminate every successful turn before its first token,
    so the guard is deliberately asymmetric.
    """

    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())

    async with turn.guarded_setup():
        pass

    assert turn.is_closed is False
    assert _row(brain_session_factory, turn.brain_run_id).outcome is None


async def test_the_original_exception_is_not_masked(fake_bus, brain_session_factory):
    """The HTTP contract must be exactly what it was before the Brain existed."""

    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())

    with pytest.raises(HTTPException) as caught:
        async with turn.guarded_setup():
            raise HTTPException(status_code=404, detail="thread_not_found")

    assert caught.value.status_code == 404
    assert caught.value.detail == "thread_not_found"


async def test_a_rejected_request_does_not_write_memory(fake_bus, brain_session_factory):
    """A thread the caller does not own must not gain a memory of the attempt.

    ``fail`` deliberately preserves the user's utterance when *inference*
    failed. A request that never became a servable turn is different: writing
    it would create the record the ownership check just refused.
    """

    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())

    with pytest.raises(HTTPException):
        async with turn.guarded_setup():
            raise HTTPException(status_code=409, detail="thread_owner_not_established")

    assert fake_bus.written == []


# ---------------------------------------------------------------------------
# Exactly once.
# ---------------------------------------------------------------------------


async def test_closure_is_idempotent_across_nested_guards(fake_bus, brain_session_factory):
    """Two enclosing layers both finalising must not produce two outcomes."""

    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())

    with pytest.raises(HTTPException):
        async with turn.guarded_setup():
            async with turn.guarded_setup():
                raise HTTPException(status_code=404, detail="thread_not_found")

    trace = load_trace(turn.brain_run_id, session_factory=brain_session_factory)
    assert trace.steps().count("run_closed") == 1


async def test_the_backstop_is_a_noop_after_an_explicit_close(fake_bus, brain_session_factory):
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()
    turn.decide(BrainDecision(engine_ref="a:b", sovereignty_class="local", selection_reason="test"))
    await turn.complete("an answer")

    turn.close_if_open_sync()  # the stream generator's `finally`

    row = _row(brain_session_factory, turn.brain_run_id)
    assert row.outcome == "completed", "a delivered answer must not be rewritten as failed"
    trace = load_trace(turn.brain_run_id, session_factory=brain_session_factory)
    assert trace.steps().count("run_closed") == 1


async def test_a_failure_is_never_rewritten_as_completed(fake_bus, brain_session_factory):
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()
    await turn.fail(EngineUnreachable("transport_error"))

    turn.close_if_open_sync()
    assert await turn.close_from_exception(RuntimeError("late")) is None

    assert _row(brain_session_factory, turn.brain_run_id).outcome == "failed"


# ---------------------------------------------------------------------------
# Cancellation and teardown.
# ---------------------------------------------------------------------------


def test_client_disconnect_closes_the_run_without_awaiting(fake_bus, brain_session_factory):
    """``close_if_open_sync`` is what a torn-down generator can actually call.

    Awaiting a memory write while ``GeneratorExit`` is propagating can itself
    raise, so the sync path writes the journal only — and never claims
    ``COMPLETED``, so an abandoned turn cannot look like a delivered answer.
    """

    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())

    turn.close_if_open_sync()

    _assert_closed(brain_session_factory, turn.brain_run_id, "failed", "client_disconnected")
    assert fake_bus.written == [], "no memory write is attempted on the teardown path"


async def test_cancellation_through_the_guard_is_classified(fake_bus, brain_session_factory):
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())

    with pytest.raises(asyncio.CancelledError):
        async with turn.guarded_setup():
            raise asyncio.CancelledError()

    _assert_closed(brain_session_factory, turn.brain_run_id, "failed", "client_disconnected")


# ---------------------------------------------------------------------------
# Failing while recording a failure.
# ---------------------------------------------------------------------------


async def test_a_broken_journal_does_not_displace_the_original_exception(fake_bus):
    """Storage is down *and* the turn failed. The caller must see their error.

    Replacing a 404 with a database error would hide the real cause from the
    user and from the log, and would make the Brain a new source of outages
    rather than an observer of them.
    """

    class BrokenFactory:
        def __call__(self):
            raise RuntimeError("database unavailable")

    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=BrokenFactory()),
    )
    turn = brain.begin(_request())

    with pytest.raises(HTTPException) as caught:
        async with turn.guarded_setup():
            raise HTTPException(status_code=404, detail="thread_not_found")

    assert caught.value.status_code == 404


async def test_a_memory_outage_during_failure_recording_still_closes_the_run(
    fake_bus, brain_session_factory
):
    fake_bus.fail_write = True
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()

    await turn.fail(EngineUnreachable("transport_error"))

    _assert_closed(brain_session_factory, turn.brain_run_id, "failed", "engine_unreachable")


# ---------------------------------------------------------------------------
# The normal paths still behave.
# ---------------------------------------------------------------------------


async def test_a_normal_completion_is_recorded_as_completed(fake_bus, brain_session_factory):
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()
    turn.decide(BrainDecision(engine_ref="a:b", sovereignty_class="local", selection_reason="test"))
    await turn.complete("delivered")

    _assert_closed(brain_session_factory, turn.brain_run_id, "completed", None)


async def test_a_recall_outage_still_reaches_a_terminal_state(fake_bus, brain_session_factory):
    fake_bus.fail_recall = True
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()
    turn.decide(BrainDecision(engine_ref="a:b", sovereignty_class="local", selection_reason="test"))
    await turn.complete("answered without recall")

    _assert_closed(brain_session_factory, turn.brain_run_id, "degraded", None)


async def test_no_path_leaves_the_run_open(fake_bus, brain_session_factory):
    """A sweep over every terminal API, asserting the row is never left NULL."""

    brain = _brain(fake_bus, brain_session_factory)
    run_ids = []

    complete_turn = brain.begin(_request())
    await complete_turn.prepare()
    await complete_turn.complete("done")
    run_ids.append(complete_turn.brain_run_id)

    fail_turn = brain.begin(_request())
    await fail_turn.prepare()
    await fail_turn.fail(EngineUnreachable("transport_error"))
    run_ids.append(fail_turn.brain_run_id)

    refuse_turn = brain.begin(_request())
    await refuse_turn.refuse(FailureKind.ENGINE_UNREACHABLE, "unavailable")
    run_ids.append(refuse_turn.brain_run_id)

    guard_turn = brain.begin(_request())
    with pytest.raises(HTTPException):
        async with guard_turn.guarded_setup():
            raise HTTPException(status_code=404, detail="thread_not_found")
    run_ids.append(guard_turn.brain_run_id)

    teardown_turn = brain.begin(_request())
    teardown_turn.close_if_open_sync()
    run_ids.append(teardown_turn.brain_run_id)

    for run_id in run_ids:
        row = _row(brain_session_factory, run_id)
        assert row.outcome is not None, f"run {run_id} was left open"
        assert row.finished_at is not None


# ---------------------------------------------------------------------------
# The documented classification rule (ADR-0038 / _STATUS_CLASSIFICATION).
# ---------------------------------------------------------------------------


def test_no_available_engine_refuses_rather_than_fails():
    """503 is REFUSED. Nothing broke — there was simply nothing to run on.

    This is the case a status-class rule gets wrong. Reporting a capacity
    shortage as a defect would page an operator for every busy minute.
    """

    outcome, kind, _ = classify_exception(
        HTTPException(status_code=503, detail="youtab_chat/engine-temporarily-unavailable")
    )
    assert outcome is BrainOutcome.REFUSED
    assert kind is FailureKind.ENGINE_UNREACHABLE


def test_a_registered_but_unimplemented_engine_fails():
    """501 is FAILED. The platform advertised a tier it cannot serve.

    Same status class as 503 and the opposite answer, which is exactly why the
    rule is "did something break", not "which 5xx was it".
    """

    outcome, kind, _ = classify_exception(
        HTTPException(status_code=501, detail="executor_not_registered")
    )
    assert outcome is BrainOutcome.FAILED
    assert kind is FailureKind.ENGINE_NOT_EXECUTABLE


def test_the_two_5xx_cases_are_distinguishable():
    """An operator must be able to separate "no capacity" from "we are broken"."""

    unavailable = classify_exception(HTTPException(status_code=503, detail="x"))
    unimplemented = classify_exception(HTTPException(status_code=501, detail="y"))
    assert unavailable[0] is not unimplemented[0]
    assert unavailable[1] is not unimplemented[1]


def test_an_unrecognised_5xx_fails_conservatively():
    """Unknown server errors page rather than hide.

    An over-reported incident is cheaper than a defect nobody was told about.
    """

    outcome, kind, _ = classify_exception(HTTPException(status_code=502, detail="bad gateway"))
    assert outcome is BrainOutcome.FAILED
    assert kind is FailureKind.INTERNAL_ERROR


def test_an_unrecognised_4xx_refuses():
    outcome, kind, _ = classify_exception(HTTPException(status_code=403, detail="forbidden"))
    assert outcome is BrainOutcome.REFUSED
    assert kind is FailureKind.REQUEST_REJECTED
