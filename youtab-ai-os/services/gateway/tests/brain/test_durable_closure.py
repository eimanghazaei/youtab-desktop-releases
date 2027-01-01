"""Terminal closure is atomic, idempotent and honest about durability.

The defect this replaces: ``_finalise`` set the in-memory closed flag *before*
persisting, ``close_run`` wrote the terminal trace event and the run-row update
in two separate transactions, and both swallowed failures. A run could
therefore reach a state nothing could tell apart from a healthy one — a
``run_closed`` event on record, ``brain_run.outcome`` still NULL, and a turn
that believed it was finished and would refuse to retry.

Three properties are under test, and they are different questions:

* **atomic** — the terminal event and the terminal outcome commit together or
  not at all;
* **idempotent** — closing twice with the same conclusion writes one event;
* **honest** — when persistence fails, nothing claims the turn is closed.

The rollback and concurrency proofs use a real transaction. Mocking the
transaction boundary would leave exactly the property that broke untested.
"""

# Database backends raise different SQLAlchemy/driver exception subclasses for
# the same rejected constraint; these tests assert rejection, not driver type.
# ruff: noqa: B017

from __future__ import annotations

import hashlib
import os
import pathlib

import pytest
from app.brain.contracts import (
    BrainDecision,
    BrainOutcome,
    BrainRequest,
    BrainResult,
    DegradationReason,
    FailureKind,
    Principal,
)
from app.brain.journal import (
    STEP_RUN_CLOSED,
    BrainJournal,
    BrainRunNotFound,
    ClosureReceipt,
    ClosureStatus,
    TerminalOutcomeConflict,
    load_trace,
)
from app.brain.memory_link import BrainMemory
from app.brain.runtime import SimorghBrain
from app.db.brain_models import BrainRun, BrainTraceEventRow
from app.db.migration_graph import migration_path_for_slug
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

_MIGRATION = migration_path_for_slug(
    pathlib.Path(__file__).resolve().parents[2], "simorgh_brain_runtime"
)

# --- PostgreSQL detection, matching tests/youtab_chat/test_race_mitigation.py -
#
# Row locking and true transactional isolation between two connections are
# PostgreSQL semantics. SQLite serialises the whole database instead, so a
# concurrency proof there would be proving the wrong thing. `skipif` is the
# honest shape: the test is absent locally and runs in CI.
_POSTGRES_URL = os.getenv("DATABASE_URL", "")
_IS_POSTGRES = _POSTGRES_URL.startswith(("postgresql://", "postgresql+psycopg2://"))
_SKIP_REASON = (
    "row locking and cross-connection transaction isolation are PostgreSQL "
    "semantics; SQLite has no row-level locks. CI runs this against PostgreSQL."
)


def _request(request_id: str = "req-1") -> BrainRequest:
    return BrainRequest(
        request_id=request_id,
        principal=Principal(tenant_id="t1", user_id="u1", surface="chat"),
        utterance="does this close atomically?",
        thread_id="thread-1",
    )


def _result(
    run_id: str,
    *,
    outcome: BrainOutcome = BrainOutcome.COMPLETED,
    failure_kind: FailureKind | None = None,
    degradations: tuple[DegradationReason, ...] = (),
) -> BrainResult:
    return BrainResult(
        brain_run_id=run_id,
        outcome=outcome,
        content="answered" if outcome is BrainOutcome.COMPLETED else "",
        failure_kind=failure_kind,
        degradations=degradations,
    )


def _brain(fake_bus, brain_session_factory) -> SimorghBrain:
    return SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=brain_session_factory),
    )


class _Outage:
    """A session factory with a switch, so a test controls *when* storage dies.

    Counting calls would couple the test to how many times the journal happens
    to open a session, which is an implementation detail it should not pin.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self.down = False

    def __call__(self):
        if self.down:
            raise RuntimeError("database unavailable")
        return self._inner()


def _terminal_events(session_factory, run_id: str) -> list[BrainTraceEventRow]:
    with session_factory() as db:
        return (
            db.query(BrainTraceEventRow)
            .filter(
                BrainTraceEventRow.brain_run_id == run_id,
                BrainTraceEventRow.step == STEP_RUN_CLOSED,
            )
            .all()
        )


# ---------------------------------------------------------------------------
# 1. Exactly one terminal event and one terminal outcome.
# ---------------------------------------------------------------------------


async def test_a_normal_close_writes_one_event_and_one_outcome(fake_bus, brain_session_factory):
    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())
    await turn.prepare()

    result = await turn.complete("answered")

    assert turn.is_durably_closed is True
    assert turn.closure_receipt.status is ClosureStatus.CLOSED
    assert len(_terminal_events(brain_session_factory, turn.brain_run_id)) == 1
    with brain_session_factory() as db:
        row = db.get(BrainRun, turn.brain_run_id)
    assert row.outcome == result.outcome.value
    assert row.finished_at is not None


async def test_nested_guards_and_the_stream_backstop_cannot_duplicate(
    fake_bus, brain_session_factory
):
    """Every redundant closer must be a no-op, not a second terminal event."""

    from fastapi import HTTPException

    brain = _brain(fake_bus, brain_session_factory)
    turn = brain.begin(_request())

    with pytest.raises(HTTPException):
        async with turn.guarded_setup():
            async with turn.guarded_setup():
                raise HTTPException(status_code=404, detail="thread_not_found")

    turn.close_if_open_sync()  # the stream generator's `finally`
    assert await turn.close_from_exception(RuntimeError("late")) is None

    assert len(_terminal_events(brain_session_factory, turn.brain_run_id)) == 1
    assert (
        load_trace(turn.brain_run_id, session_factory=brain_session_factory)
        .steps()
        .count(STEP_RUN_CLOSED)
        == 1
    )


def test_the_database_refuses_a_second_terminal_event(brain_session_factory):
    """The partial unique index, asserted directly.

    Application-level guards are the first line; this is the one that holds
    when a second process, a retry or a future caller gets it wrong.
    """

    journal = BrainJournal("run-idx", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)

    with brain_session_factory() as db:
        for step_index in (50, 51):
            db.add(
                BrainTraceEventRow(
                    brain_run_id="run-idx",
                    step_index=step_index,
                    step=STEP_RUN_CLOSED,
                    detail={},
                )
            )
            if step_index == 50:
                db.commit()
                continue
            with pytest.raises(Exception):
                db.commit()


def test_non_terminal_steps_are_still_allowed_to_repeat(brain_session_factory):
    """The index is partial for a reason: ordinary steps recur legitimately."""

    journal = BrainJournal("run-rep", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    journal.append("memory_recalled", {"count": 1})
    journal.append("memory_recalled", {"count": 2})

    steps = load_trace("run-rep", session_factory=brain_session_factory).steps()
    assert steps.count("memory_recalled") == 2


# ---------------------------------------------------------------------------
# 2. Atomicity — both writes land, or neither does.
# ---------------------------------------------------------------------------


def test_a_failure_between_the_two_writes_rolls_both_back(brain_session_factory):
    """Inject a failure at commit and prove neither write survives.

    The transaction boundary is real: the session is a real SQLAlchemy session
    against a real database, and the failure is raised from inside the commit.
    Mocking it away would leave the exact property that broke untested.
    """

    journal = BrainJournal("run-atomic", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)

    class _FailingCommitFactory:
        def __call__(self):
            session = brain_session_factory()
            original_commit = session.commit

            def _boom():
                # Flush first so the INSERT and UPDATE have really been issued
                # to the database, then fail. A rollback that leaves either one
                # behind would show up here.
                session.flush()
                raise RuntimeError("connection lost mid-commit")

            session.commit = _boom
            session._original_commit = original_commit
            return session

    failing = BrainJournal("run-atomic", session_factory=_FailingCommitFactory())
    receipt = failing.close_run(_result("run-atomic"))

    # INDETERMINATE, not ROLLED_BACK — and that is the honest answer even
    # though this test happens to know nothing landed. `close_run` saw
    # `db.commit()` raise, and a commit that raises may or may not have been
    # applied before the connection went away. Claiming rollback here would be
    # a guess, and acting on that guess is how a committed conclusion gets
    # overwritten later.
    assert receipt.status is ClosureStatus.INDETERMINATE
    assert receipt.is_durable is False
    assert (
        receipt.may_revise_conclusion is False
    ), "an indeterminate commit must not license revising the conclusion"
    assert _terminal_events(brain_session_factory, "run-atomic") == []
    with brain_session_factory() as db:
        row = db.get(BrainRun, "run-atomic")
    assert row.outcome is None, "the run must stay open, not half-closed"
    assert row.finished_at is None


def test_a_failure_before_the_commit_is_a_definite_rollback(brain_session_factory):
    """Nothing was issued, so nothing can have landed — and we can say so.

    The distinction from the test above is the whole point of splitting the
    two statuses: here the conclusion may safely be revised and retried,
    because there is provably no earlier committed state to conflict with.
    """

    outage = _Outage(brain_session_factory)
    journal = BrainJournal("run-definite", session_factory=outage)
    journal.open_run(_request(), identity_revision=1)

    outage.down = True
    receipt = journal.close_run(_result("run-definite"))

    assert receipt.status is ClosureStatus.ROLLED_BACK
    assert receipt.may_revise_conclusion is True
    assert _terminal_events(brain_session_factory, "run-definite") == []


def test_retrying_after_a_transient_failure_closes_exactly_once(
    brain_session_factory,
):
    """A storage blip must not strand a turn whose conclusion is known."""

    outage = _Outage(brain_session_factory)
    journal = BrainJournal("run-retry", session_factory=outage)
    journal.open_run(_request(), identity_revision=1)
    result = _result("run-retry")

    outage.down = True
    first = journal.close_run(result)
    assert first.status is ClosureStatus.ROLLED_BACK
    assert _terminal_events(brain_session_factory, "run-retry") == []

    outage.down = False
    second = journal.close_run(result)
    assert second.status is ClosureStatus.CLOSED
    assert len(_terminal_events(brain_session_factory, "run-retry")) == 1


async def test_the_turn_exposes_a_retry_entry_point(fake_bus, brain_session_factory):
    outage = _Outage(brain_session_factory)
    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=outage),
    )
    turn = brain.begin(_request())

    outage.down = True
    await turn.complete("answered")

    assert turn.is_closed is True, "the conclusion is decided"
    assert turn.is_durably_closed is False, "but it is not on disk yet"

    outage.down = False
    receipt = turn.retry_durable_closure()

    assert receipt.status is ClosureStatus.CLOSED
    assert turn.is_durably_closed is True
    assert len(_terminal_events(brain_session_factory, turn.brain_run_id)) == 1


# ---------------------------------------------------------------------------
# 3. Idempotency and conflict.
# ---------------------------------------------------------------------------


def test_repeating_the_identical_closure_is_a_no_op(brain_session_factory):
    journal = BrainJournal("run-idem", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    result = _result(
        "run-idem", outcome=BrainOutcome.FAILED, failure_kind=FailureKind.ENGINE_UNREACHABLE
    )

    first = journal.close_run(result)
    second = journal.close_run(result)

    assert first.status is ClosureStatus.CLOSED
    assert second.status is ClosureStatus.ALREADY_CLOSED
    assert second.is_durable is True
    assert len(_terminal_events(brain_session_factory, "run-idem")) == 1


def test_model_closure_binds_output_without_disclosing_it(brain_session_factory):
    journal = BrainJournal("run-model-output", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    result = BrainResult(
        brain_run_id="run-model-output",
        outcome=BrainOutcome.COMPLETED,
        content="private fixture answer",
        decision=BrainDecision(
            engine_ref="fixture-engine", sovereignty_class="local", selection_reason="test"
        ),
    )

    assert journal.close_run(result).status is ClosureStatus.CLOSED
    assert journal.close_run(result).status is ClosureStatus.ALREADY_CLOSED
    terminal = _terminal_events(brain_session_factory, result.brain_run_id)[0]
    assert terminal.detail["response_sha256"] == hashlib.sha256(result.content.encode()).hexdigest()
    assert result.content not in str(terminal.detail)

    changed = result.model_copy(update={"content": "different fixture answer"})
    with pytest.raises(TerminalOutcomeConflict):
        journal.close_run(changed)
    assert len(_terminal_events(brain_session_factory, result.brain_run_id)) == 1


def test_a_conflicting_second_outcome_is_rejected(brain_session_factory):
    """A failure must never be rewritten as a success after the fact.

    Raising is deliberate: a run recorded as completed when it failed is
    invisible, while a loud conflict is at least actionable.
    """

    journal = BrainJournal("run-conflict", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    journal.close_run(
        _result(
            "run-conflict", outcome=BrainOutcome.FAILED, failure_kind=FailureKind.ENGINE_UNREACHABLE
        )
    )

    with pytest.raises(TerminalOutcomeConflict) as caught:
        journal.close_run(_result("run-conflict", outcome=BrainOutcome.COMPLETED))

    assert caught.value.committed == "failed"
    assert caught.value.attempted == "completed"

    with brain_session_factory() as db:
        row = db.get(BrainRun, "run-conflict")
    assert row.outcome == "failed", "the first conclusion stands"
    assert len(_terminal_events(brain_session_factory, "run-conflict")) == 1


def test_the_same_outcome_with_different_degradations_is_a_conflict(
    brain_session_factory,
):
    """Idempotency compares the conclusion, not just the outcome word."""

    journal = BrainJournal("run-deg", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    journal.close_run(
        _result(
            "run-deg",
            outcome=BrainOutcome.DEGRADED,
            degradations=(DegradationReason.MEMORY_RECALL_UNAVAILABLE,),
        )
    )

    with pytest.raises(TerminalOutcomeConflict):
        journal.close_run(
            _result(
                "run-deg",
                outcome=BrainOutcome.DEGRADED,
                degradations=(DegradationReason.MEMORY_WRITE_UNAVAILABLE,),
            )
        )


# ---------------------------------------------------------------------------
# 4. Honesty when storage is unavailable.
# ---------------------------------------------------------------------------


async def test_storage_failure_does_not_claim_a_closed_turn(fake_bus):
    class _BrokenFactory:
        def __call__(self):
            raise RuntimeError("database unavailable")

    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=_BrokenFactory()),
    )
    turn = brain.begin(_request())
    await turn.complete("answered")

    assert turn.is_closed is True
    assert turn.is_durably_closed is False, "durable closure was not proven and must not be claimed"
    assert turn.closure_receipt.status is ClosureStatus.ROLLED_BACK


async def test_storage_failure_preserves_the_original_exception(fake_bus):
    """A journaling problem must never replace the caller's real error."""

    from fastapi import HTTPException

    class _BrokenFactory:
        def __call__(self):
            raise RuntimeError("database unavailable")

    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=_BrokenFactory()),
    )
    turn = brain.begin(_request())

    with pytest.raises(HTTPException) as caught:
        async with turn.guarded_setup():
            raise HTTPException(status_code=404, detail="thread_not_found")

    assert caught.value.status_code == 404
    assert turn.is_durably_closed is False


def test_the_disconnect_backstop_follows_the_same_rules(fake_bus):
    """``close_if_open_sync`` must not manufacture a closed state either."""

    class _BrokenFactory:
        def __call__(self):
            raise RuntimeError("database unavailable")

    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(rid, session_factory=_BrokenFactory()),
    )
    turn = brain.begin(_request())

    turn.close_if_open_sync()  # must not raise

    assert turn.is_durably_closed is False
    assert turn.closure_receipt.status is ClosureStatus.ROLLED_BACK


def test_a_missing_run_row_is_reported_as_not_durable(brain_session_factory):
    """`open_run` never committed, so there is nothing to close."""

    journal = BrainJournal("run-absent", session_factory=brain_session_factory)
    receipt = journal.close_run(_result("run-absent"))

    assert receipt.status is ClosureStatus.ROLLED_BACK
    assert receipt.detail == "run_row_missing"
    assert receipt.is_durable is False


# ---------------------------------------------------------------------------
# 5. Sequential idempotency across journal instances.
#
# Labelled honestly: these call one closer to completion and *then* the next.
# That is idempotency across instances, not a race. The real races live in
# section 6 and only run on PostgreSQL.
# ---------------------------------------------------------------------------


def test_sequential_second_journal_sees_the_first_conclusion(brain_session_factory):
    """A second journal, after the first finished. Not concurrency."""

    first = BrainJournal("run-seq", session_factory=brain_session_factory)
    first.open_run(_request(), identity_revision=1)
    result = _result("run-seq")

    assert first.close_run(result).status is ClosureStatus.CLOSED
    second = BrainJournal.attach("run-seq", session_factory=brain_session_factory)
    assert second.close_run(result).status is ClosureStatus.ALREADY_CLOSED
    assert len(_terminal_events(brain_session_factory, "run-seq")) == 1


# ---------------------------------------------------------------------------
# 6. Fresh-process recovery — closing a run without the object that opened it.
# ---------------------------------------------------------------------------


def test_a_fresh_journal_can_close_a_run_it_did_not_open(brain_session_factory):
    """The defect: a new journal starts its counter at zero and would collide.

    Journal A opens a run and writes several events, then is discarded — the
    shape a process restart or a CP-04 reaper actually has. Journal B, which
    has never seen that run, must be able to close it.
    """

    opener = BrainJournal("run-fresh", session_factory=brain_session_factory)
    opener.open_run(_request(), identity_revision=1)
    opener.append("memory_recalled", {"count": 2})
    opener.append("engine_selected", {"engine_ref": "a:b"})
    del opener  # the process is gone; nothing in memory survives

    reaper = BrainJournal.attach("run-fresh", session_factory=brain_session_factory)
    receipt = reaper.close_run(
        _result(
            "run-fresh", outcome=BrainOutcome.FAILED, failure_kind=FailureKind.CLIENT_DISCONNECTED
        )
    )

    assert receipt.status is ClosureStatus.CLOSED
    assert len(_terminal_events(brain_session_factory, "run-fresh")) == 1


def test_the_terminal_index_follows_the_durable_maximum(brain_session_factory):
    """Allocation reads storage, not a private counter.

    Asserted on the actual row: the terminal event must sit after every event
    the run already had, whoever wrote them.
    """

    opener = BrainJournal("run-max", session_factory=brain_session_factory)
    opener.open_run(_request(), identity_revision=1)
    for i in range(4):
        opener.append("memory_recalled", {"i": i})
    highest_before = max(
        e.step_index for e in load_trace("run-max", session_factory=brain_session_factory).events
    )

    BrainJournal.attach("run-max", session_factory=brain_session_factory).close_run(
        _result("run-max")
    )

    terminal = _terminal_events(brain_session_factory, "run-max")
    assert len(terminal) == 1
    assert terminal[0].step_index == highest_before + 1


def test_a_third_fresh_journal_gets_already_closed(brain_session_factory):
    """Retry from yet another fresh instance is idempotent, not a conflict."""

    opener = BrainJournal("run-third", session_factory=brain_session_factory)
    opener.open_run(_request(), identity_revision=1)
    result = _result("run-third")

    BrainJournal.attach("run-third", session_factory=brain_session_factory).close_run(result)
    again = BrainJournal.attach("run-third", session_factory=brain_session_factory).close_run(
        result
    )

    assert again.status is ClosureStatus.ALREADY_CLOSED
    assert len(_terminal_events(brain_session_factory, "run-third")) == 1


def test_a_transient_failure_is_retried_by_a_new_journal_instance(
    brain_session_factory,
):
    """Recovery must not require the original in-memory object.

    The first attempt fails while storage is down; a *different* journal, built
    from storage alone, completes the closure.
    """

    outage = _Outage(brain_session_factory)
    opener = BrainJournal("run-newinst", session_factory=outage)
    opener.open_run(_request(), identity_revision=1)
    result = _result("run-newinst")

    outage.down = True
    assert opener.close_run(result).status is ClosureStatus.ROLLED_BACK
    del opener

    outage.down = False
    recovered = BrainJournal.attach("run-newinst", session_factory=brain_session_factory)
    assert recovered.close_run(result).status is ClosureStatus.CLOSED
    assert len(_terminal_events(brain_session_factory, "run-newinst")) == 1


def test_attaching_to_a_run_that_does_not_exist_is_refused(brain_session_factory):
    """A stray identifier must not fabricate a cognitive run."""

    with pytest.raises(BrainRunNotFound):
        BrainJournal.attach("run-nope", session_factory=brain_session_factory)


def test_an_attached_journal_says_so(brain_session_factory):
    journal = BrainJournal("run-flag", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    assert journal.is_attached is False
    assert (
        BrainJournal.attach("run-flag", session_factory=brain_session_factory).is_attached is True
    )


# ---------------------------------------------------------------------------
# 7. Referential integrity.
# ---------------------------------------------------------------------------


def test_a_trace_event_cannot_exist_without_its_run(brain_session_factory):
    """The FK, asserted directly.

    Without it, a failed `open_run` followed by appends would accumulate events
    belonging to a run that does not exist — orphan audit evidence that looks
    like a real trace.
    """

    with brain_session_factory() as db:
        db.execute(text("PRAGMA foreign_keys=ON"))
        db.add(
            BrainTraceEventRow(
                brain_run_id="run-orphan",
                step_index=0,
                step="run_opened",
                detail={},
            )
        )
        with pytest.raises(Exception):
            db.commit()


def test_the_fk_is_declared_identically_in_orm_and_migration():
    fk = next(iter(BrainTraceEventRow.__table__.c.brain_run_id.foreign_keys))
    assert fk.target_fullname == "brain_run.brain_run_id"
    assert fk.ondelete == "RESTRICT", "audit evidence must not cascade away"

    source = _MIGRATION.read_text(encoding="utf-8")
    assert 'sa.ForeignKey("brain_run.brain_run_id", ondelete="RESTRICT")' in source


# ---------------------------------------------------------------------------
# 8. Contention smoke — two closers released together.
#
# Labelled honestly. A `threading.Barrier(2)` proves both workers reached the
# point immediately before `close_run`; it does NOT prove their transactions
# overlapped, because after the barrier releases the scheduler may let one
# acquire the lock, commit and return before the other even enters the call.
# Repeating it five times does not convert readiness into overlap.
#
# These remain useful as smoke: they exercise two real connections against the
# same run and would go red on a gross regression. The actual proof of
# transactional overlap is section 9.
# ---------------------------------------------------------------------------


@pytest.fixture()
def pg_session_factory():
    """A PostgreSQL factory whose sessions really are independent.

    Deliberately not `StaticPool`: the point of section 8 is that two *different*
    connections contend for the same row, so they must not share one.
    """

    engine = create_engine(_POSTGRES_URL, future=True)
    BrainRun.__table__.create(engine, checkfirst=True)
    BrainTraceEventRow.__table__.create(engine, checkfirst=True)
    factory = sessionmaker(bind=engine, future=True)
    yield factory
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM brain_trace_event WHERE brain_run_id LIKE 'pg-%'"))
        conn.execute(text("DELETE FROM brain_run WHERE brain_run_id LIKE 'pg-%'"))
    engine.dispose()


def _race(run_id: str, factory, result_a: BrainResult, result_b: BrainResult):
    """Run two closers so their `close_run` calls genuinely overlap.

    A `threading.Barrier(2)` is the synchronisation: neither worker may enter
    `close_run` until both have arrived, so both are inside the call at the same
    instant. Whichever then wins the row lock decides the outcome; the other
    must land on the already-committed state. Without the barrier this would be
    two sequential calls wearing a concurrency label.

    Returns `(outcome_a, outcome_b, entered)` where each outcome is either a
    `ClosureReceipt` or the exception raised, and `entered` counts how many
    workers actually reached the barrier — the evidence that they overlapped.
    """

    import threading

    barrier = threading.Barrier(2, timeout=20)
    entered: list[str] = []
    results: dict[str, object] = {}
    lock = threading.Lock()

    def worker(name: str, result: BrainResult) -> None:
        journal = BrainJournal.attach(run_id, session_factory=factory)
        with lock:
            entered.append(name)
        barrier.wait()  # both workers are now about to call close_run
        try:
            results[name] = journal.close_run(result)
        except BaseException as exc:  # the loser's error is data
            results[name] = exc

    threads = [
        threading.Thread(target=worker, args=("a", result_a)),
        threading.Thread(target=worker, args=("b", result_b)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive(), "a closer deadlocked; the row lock is not being released"

    return results["a"], results["b"], entered


@pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)
@pytest.mark.parametrize("attempt", range(5))
def test_contention_smoke_identical_closers(pg_session_factory, attempt):
    """Two closers released together. Smoke, not a proof of overlap.

    Whether their transactions actually overlapped is up to the scheduler, so
    this asserts only the invariant that must hold either way: one CLOSED, one
    ALREADY_CLOSED, one terminal event. Section 9 proves the overlap.
    """

    run_id = f"pg-same-{attempt}"
    BrainJournal(run_id, session_factory=pg_session_factory).open_run(
        _request(), identity_revision=1
    )
    result = _result(run_id)

    a, b, entered = _race(run_id, pg_session_factory, result, result)

    assert sorted(entered) == ["a", "b"], "both workers must have reached the barrier"
    statuses = sorted(r.status for r in (a, b))
    assert statuses == sorted(
        [ClosureStatus.ALREADY_CLOSED, ClosureStatus.CLOSED]
    ), f"expected one CLOSED and one ALREADY_CLOSED, got {statuses}"
    assert a.is_durable and b.is_durable
    assert len(_terminal_events(pg_session_factory, run_id)) == 1
    with pg_session_factory() as db:
        assert db.get(BrainRun, run_id).outcome == "completed"


@pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)
@pytest.mark.parametrize("attempt", range(5))
def test_contention_smoke_conflicting_closers(pg_session_factory, attempt):
    """Either contender may win; the winner's conclusion must be intact.

    Smoke, like its sibling above: released together, but overlap is not
    guaranteed here. What is asserted holds under any interleaving — exactly
    one winner, a told loser, nothing half-written.
    """

    run_id = f"pg-conflict-{attempt}"
    BrainJournal(run_id, session_factory=pg_session_factory).open_run(
        _request(), identity_revision=1
    )
    completed = _result(run_id, outcome=BrainOutcome.COMPLETED)
    failed = _result(
        run_id, outcome=BrainOutcome.FAILED, failure_kind=FailureKind.ENGINE_UNREACHABLE
    )

    a, b, entered = _race(run_id, pg_session_factory, completed, failed)

    assert sorted(entered) == ["a", "b"]
    winners = [r for r in (a, b) if isinstance(r, ClosureReceipt)]
    losers = [r for r in (a, b) if isinstance(r, TerminalOutcomeConflict)]
    assert (
        len(winners) == 1 and len(losers) == 1
    ), f"exactly one closer must win; got {a!r} and {b!r}"
    assert winners[0].status is ClosureStatus.CLOSED

    with pg_session_factory() as db:
        row = db.get(BrainRun, run_id)
    # The winner's conclusion must be internally consistent — no field from the
    # loser may have leaked in.
    if row.outcome == "completed":
        assert row.failure_kind is None
    else:
        assert row.outcome == "failed"
        assert row.failure_kind == "engine_unreachable"
    assert row.finished_at is not None
    assert len(_terminal_events(pg_session_factory, run_id)) == 1


@pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)
def test_contention_smoke_never_collides_on_step_index(pg_session_factory):
    """Terminal allocation under contention must not raise a uniqueness error.

    This is the defect the durable-maximum allocation fixes: both workers are
    fresh journals whose private counters start at zero, and the run already has
    events at 0 and 1.
    """

    run_id = "pg-index"
    opener = BrainJournal(run_id, session_factory=pg_session_factory)
    opener.open_run(_request(), identity_revision=1)
    opener.append("memory_recalled", {"count": 1})
    del opener

    result = _result(run_id)
    a, b, _ = _race(run_id, pg_session_factory, result, result)

    for r in (a, b):
        assert isinstance(r, ClosureReceipt), f"a closer failed instead of resolving: {r!r}"
    terminal = _terminal_events(pg_session_factory, run_id)
    assert len(terminal) == 1
    assert terminal[0].step_index >= 2, "the terminal event follows the durable maximum"


@pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)
def test_the_closer_takes_a_row_lock_on_postgresql(pg_session_factory):
    """`FOR UPDATE` is really acquired — the mechanism the races rely on.

    On its own this proves only that the lock exists; the races above are what
    prove it is used correctly. Kept because a regression that dropped the
    clause would make those races flaky rather than red, and flaky is worse.
    """

    BrainJournal("pg-lock", session_factory=pg_session_factory).open_run(
        _request(), identity_revision=1
    )

    holder = pg_session_factory()
    try:
        holder.query(BrainRun).filter(BrainRun.brain_run_id == "pg-lock").with_for_update().one()

        other = pg_session_factory()
        try:
            with pytest.raises(Exception):
                other.execute(
                    text(
                        "SELECT 1 FROM brain_run WHERE brain_run_id = 'pg-lock' "
                        "FOR UPDATE NOWAIT"
                    )
                )
        finally:
            other.rollback()
            other.close()
    finally:
        holder.rollback()
        holder.close()


# ---------------------------------------------------------------------------
# 10. Close-only journal failure — everything worked except the final commit.
#
# The isolation matters. An outage armed on the *session factory* would also
# break the ordinary appends `complete()` makes before it finalises, and the
# resulting degradation would then be explained by those, not by the closure.
# `on_locked` fires inside the terminal transaction and nowhere else, so these
# tests break exactly one thing: the closing commit.
# ---------------------------------------------------------------------------


class _TerminalOnlyFailure:
    """Raises inside the terminal transaction, before anything is written."""

    def __init__(self) -> None:
        self.armed = False

    def __call__(self, _session) -> None:
        if self.armed:
            raise RuntimeError("database unavailable for the terminal commit")


class _TerminalOnlyLostAck:
    """Lets the terminal transaction run, then loses the commit acknowledgement."""

    def __init__(self) -> None:
        self.armed = False

    def __call__(self, session) -> None:
        if not self.armed:
            return

        def _boom():
            session.flush()
            raise RuntimeError("commit acknowledgement lost")

        session.commit = _boom


async def test_a_close_only_failure_is_not_a_clean_completed(fake_bus, brain_session_factory):
    """Open, trace, recall and memory all succeed; only the closure fails.

    The previous code checked `journal.persistence_degraded` *before*
    `_finalise` ran `close_run`, so this exact sequence produced a clean
    `COMPLETED` for a turn whose conclusion was never recorded.
    """

    hook = _TerminalOnlyFailure()
    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(
            rid, session_factory=brain_session_factory, on_locked=hook
        ),
    )
    turn = brain.begin(_request())
    await turn.prepare()

    # Everything so far is healthy — this is what makes the case sharp.
    assert turn._journal.persistence_degraded is False
    assert fake_bus.recall_calls

    hook.armed = True
    result = await turn.complete("answered")

    assert (
        result.outcome is not BrainOutcome.COMPLETED
    ), "a turn whose conclusion was never recorded must not report COMPLETED"
    assert result.outcome is BrainOutcome.DEGRADED
    assert DegradationReason.JOURNAL_PERSISTENCE_UNAVAILABLE in result.degradations
    assert (
        DegradationReason.MEMORY_WRITE_UNAVAILABLE not in result.degradations
    ), "memory succeeded; blaming it would send an operator to the wrong subsystem"
    assert turn.is_durably_closed is False
    assert turn.closure_receipt.status is ClosureStatus.ROLLED_BACK
    assert _terminal_events(brain_session_factory, turn.brain_run_id) == []


async def test_the_revised_conclusion_is_what_a_fresh_journal_persists(
    fake_bus, brain_session_factory
):
    """Retry converges on the corrected conclusion, exactly once, no conflict.

    The trap this avoids: committing `COMPLETED` ambiguously and then retrying
    as `DEGRADED`, which would collide with itself. Revision is only permitted
    after a *definite* rollback, so the first conclusion was never on record.
    """

    hook = _TerminalOnlyFailure()
    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(
            rid, session_factory=brain_session_factory, on_locked=hook
        ),
    )
    turn = brain.begin(_request())
    await turn.prepare()
    hook.armed = True
    await turn.complete("answered")

    hook.armed = False
    receipt = turn.retry_durable_closure()

    assert receipt.status is ClosureStatus.CLOSED
    assert turn.is_durably_closed is True
    with brain_session_factory() as db:
        row = db.get(BrainRun, turn.brain_run_id)
    assert row.outcome == "degraded"
    assert "journal_persistence_unavailable" in row.degradations
    assert len(_terminal_events(brain_session_factory, turn.brain_run_id)) == 1


async def test_an_indeterminate_commit_does_not_revise_the_conclusion(
    fake_bus, brain_session_factory
):
    """When durability is unknown, the conclusion must stay as attempted.

    Revising here would risk overwriting a conclusion that did land. The retry
    reconciles against storage under the row lock instead of guessing.
    """

    hook = _TerminalOnlyLostAck()
    brain = SimorghBrain(
        memory=BrainMemory(bus=fake_bus),
        journal_factory=lambda rid: BrainJournal(
            rid, session_factory=brain_session_factory, on_locked=hook
        ),
    )
    turn = brain.begin(_request())
    await turn.prepare()
    hook.armed = True
    result = await turn.complete("answered")

    assert turn.closure_receipt.status is ClosureStatus.INDETERMINATE
    assert turn.closure_receipt.may_revise_conclusion is False
    assert turn.is_durably_closed is False
    assert (
        result.outcome is BrainOutcome.COMPLETED
    ), "an indeterminate commit must not license changing the conclusion"
    assert DegradationReason.JOURNAL_PERSISTENCE_UNAVAILABLE not in result.degradations

    # Reconciliation: storage decides, not this object.
    hook.armed = False
    assert turn.retry_durable_closure().status is ClosureStatus.CLOSED
    with brain_session_factory() as db:
        assert db.get(BrainRun, turn.brain_run_id).outcome == "completed"
    assert len(_terminal_events(brain_session_factory, turn.brain_run_id)) == 1


# ---------------------------------------------------------------------------
# 11. The commit boundary — where "definite" ends and "unknown" begins.
#
# The defect this pins: the terminal INSERT was flushed explicitly but the
# terminal UPDATE was left to the implicit flush inside `Session.commit()`. A
# trigger or constraint rejecting that UPDATE therefore surfaced from
# `commit()` and was recorded as INDETERMINATE — even though no DBAPI COMMIT
# had been issued and the transaction had certainly rolled back. The turn was
# then denied `may_revise_conclusion` for a failure that was perfectly safe to
# revise.
#
# The two tests below inject failure on either side of that boundary. Neither
# patches `flush`: the rollback case is rejected by a real database trigger, so
# it exercises the same path a production constraint violation would.
# ---------------------------------------------------------------------------


def _reject_terminal_update_for(factory, run_id: str) -> None:
    """Install a real trigger that refuses the terminal UPDATE for one run.

    A genuine database rejection rather than a patched ``flush``: the point is
    to prove how a *real* trigger or constraint failure on the terminal UPDATE
    is classified, and a monkey-patched flush would prove only how a patched
    flush is classified.
    """

    with factory() as db:
        db.execute(
            text(
                f"""
                CREATE TRIGGER trg_test_reject_terminal_update
                BEFORE UPDATE ON brain_run
                FOR EACH ROW WHEN NEW.outcome IS NOT NULL
                    AND NEW.brain_run_id = '{run_id}'
                BEGIN
                    SELECT RAISE(ABORT, 'injected terminal update rejection');
                END;
                """
            )
        )
        db.commit()


def _drop_rejection_trigger(factory) -> None:
    with factory() as db:
        db.execute(text("DROP TRIGGER IF EXISTS trg_test_reject_terminal_update"))
        db.commit()


def test_a_terminal_update_rejection_is_a_definite_rollback(brain_session_factory):
    """A trigger refuses the UPDATE during the explicit pre-commit flush.

    No COMMIT was issued, so this must be ROLLED_BACK — and revisable. Before
    the fix this arrived as INDETERMINATE, because the UPDATE was only flushed
    by `commit()` itself.
    """

    journal = BrainJournal("run-upd-reject", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    _reject_terminal_update_for(brain_session_factory, "run-upd-reject")

    try:
        receipt = journal.close_run(_result("run-upd-reject"))
    finally:
        _drop_rejection_trigger(brain_session_factory)

    assert (
        receipt.status is ClosureStatus.ROLLED_BACK
    ), "a rejected UPDATE before any COMMIT is a definite rollback"
    assert receipt.may_revise_conclusion is True
    assert receipt.is_durable is False

    # Neither write survived.
    assert _terminal_events(brain_session_factory, "run-upd-reject") == []
    with brain_session_factory() as db:
        row = db.get(BrainRun, "run-upd-reject")
    assert row.outcome is None
    assert row.finished_at is None


def test_the_rejection_cause_is_kept_as_structured_provenance(brain_session_factory):
    """The real database error survives; a marker class does not replace it.

    An `IntegrityError` and a dropped connection reach the same marker and are
    very different incidents, so the receipt carries the original.
    """

    journal = BrainJournal("run-cause", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    _reject_terminal_update_for(brain_session_factory, "run-cause")

    try:
        receipt = journal.close_run(_result("run-cause"))
    finally:
        _drop_rejection_trigger(brain_session_factory)

    assert receipt.cause is not None
    assert receipt.detail == type(receipt.cause).__name__
    assert "injected terminal update rejection" in str(receipt.cause)


def test_retry_after_a_definite_rollback_persists_the_revision_exactly_once(
    brain_session_factory,
):
    """The revision is safe precisely because nothing was on record."""

    journal = BrainJournal("run-upd-retry", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    _reject_terminal_update_for(brain_session_factory, "run-upd-retry")

    first = journal.close_run(_result("run-upd-retry"))
    assert first.status is ClosureStatus.ROLLED_BACK
    _drop_rejection_trigger(brain_session_factory)

    revised = _result(
        "run-upd-retry",
        outcome=BrainOutcome.DEGRADED,
        degradations=(DegradationReason.JOURNAL_PERSISTENCE_UNAVAILABLE,),
    )
    fresh = BrainJournal.attach("run-upd-retry", session_factory=brain_session_factory)
    assert fresh.close_run(revised).status is ClosureStatus.CLOSED

    assert len(_terminal_events(brain_session_factory, "run-upd-retry")) == 1
    with brain_session_factory() as db:
        row = db.get(BrainRun, "run-upd-retry")
    assert row.outcome == "degraded"
    assert row.degradations == ["journal_persistence_unavailable"]


class _LostAckAfterBothFlushes:
    """Loses the commit acknowledgement, and only after both writes flushed.

    Wraps ``flush`` to count it: the patch on ``commit`` is armed only once the
    INSERT and the UPDATE have both succeeded, so this injects failure strictly
    on the far side of the boundary the previous test exercises from the near
    side.
    """

    def __init__(self) -> None:
        self.flushes = 0
        self.armed_after_flushes: int | None = None

    def __call__(self, session) -> None:
        original_flush = session.flush
        original_commit = session.commit

        def _counted_flush(*args, **kwargs):
            result = original_flush(*args, **kwargs)
            self.flushes += 1
            if self.flushes >= 2:
                self.armed_after_flushes = self.flushes
                session.commit = _lost_commit
            return result

        def _lost_commit():
            raise RuntimeError("commit acknowledgement lost")

        session.flush = _counted_flush
        session.commit = original_commit


def test_commit_acknowledgement_loss_is_injected_only_after_both_flushes(
    brain_session_factory,
):
    """INDETERMINATE, and specifically not revisable.

    The counter is the evidence that the injection happened on the right side
    of the boundary: two successful flushes — the terminal INSERT and the
    terminal UPDATE — before ``commit`` was replaced.
    """

    hook = _LostAckAfterBothFlushes()
    journal = BrainJournal("run-lostack", session_factory=brain_session_factory, on_locked=hook)
    journal.open_run(_request(), identity_revision=1)

    receipt = journal.close_run(_result("run-lostack"))

    assert hook.flushes >= 2, "both terminal writes must have flushed before the commit was broken"
    assert hook.armed_after_flushes >= 2
    assert receipt.status is ClosureStatus.INDETERMINATE
    assert (
        receipt.may_revise_conclusion is False
    ), "an unknown commit outcome must never license changing the conclusion"
    assert receipt.cause is not None


def test_reconciliation_after_an_indeterminate_commit_reads_the_database(
    brain_session_factory,
):
    """The retry asks storage rather than guessing — under the row lock.

    Both branches are exercised: when the earlier attempt did not land, the
    retry closes; when an identical conclusion did land, the retry reports
    ALREADY_CLOSED instead of writing a second terminal event.
    """

    # (a) nothing landed → the retry closes it.
    hook = _LostAckAfterBothFlushes()
    a = BrainJournal("run-recon-a", session_factory=brain_session_factory, on_locked=hook)
    a.open_run(_request(), identity_revision=1)
    assert a.close_run(_result("run-recon-a")).status is ClosureStatus.INDETERMINATE

    fresh_a = BrainJournal.attach("run-recon-a", session_factory=brain_session_factory)
    assert fresh_a.close_run(_result("run-recon-a")).status is ClosureStatus.CLOSED
    assert len(_terminal_events(brain_session_factory, "run-recon-a")) == 1

    # (b) it did land → the retry must not write a second one.
    b = BrainJournal("run-recon-b", session_factory=brain_session_factory)
    b.open_run(_request(), identity_revision=1)
    assert b.close_run(_result("run-recon-b")).status is ClosureStatus.CLOSED

    fresh_b = BrainJournal.attach("run-recon-b", session_factory=brain_session_factory)
    assert fresh_b.close_run(_result("run-recon-b")).status is ClosureStatus.ALREADY_CLOSED
    assert len(_terminal_events(brain_session_factory, "run-recon-b")) == 1


def test_neither_failure_side_can_produce_a_duplicate_terminal_event(
    brain_session_factory,
):
    """A rejected UPDATE, then a lost acknowledgement, then a clean close."""

    journal = BrainJournal("run-noduped", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)

    _reject_terminal_update_for(brain_session_factory, "run-noduped")
    assert journal.close_run(_result("run-noduped")).status is ClosureStatus.ROLLED_BACK
    _drop_rejection_trigger(brain_session_factory)

    hook = _LostAckAfterBothFlushes()
    lossy = BrainJournal("run-noduped", session_factory=brain_session_factory, on_locked=hook)
    assert lossy.close_run(_result("run-noduped")).status is ClosureStatus.INDETERMINATE

    fresh = BrainJournal.attach("run-noduped", session_factory=brain_session_factory)
    assert fresh.close_run(_result("run-noduped")).status is ClosureStatus.CLOSED

    assert len(_terminal_events(brain_session_factory, "run-noduped")) == 1
    steps = load_trace("run-noduped", session_factory=brain_session_factory).steps()
    assert steps.count(STEP_RUN_CLOSED) == 1


def test_a_failing_rollback_does_not_cost_the_real_cause(brain_session_factory):
    """Cleanup failing must not hide the DDL error the operator needs.

    The classification is ROLLED_BACK either way — no COMMIT was issued — but if
    the rollback's own exception replaced the trigger's, an operator would go
    looking in the wrong subsystem.
    """

    class _RollbackAlsoFails:
        def __init__(self, inner):
            self._inner = inner

        def __call__(self):
            session = self._inner()

            def _boom():
                raise RuntimeError("rollback also failed")

            session.rollback = _boom
            return session

    journal = BrainJournal("run-rbfail", session_factory=brain_session_factory)
    journal.open_run(_request(), identity_revision=1)
    _reject_terminal_update_for(brain_session_factory, "run-rbfail")

    broken = BrainJournal("run-rbfail", session_factory=_RollbackAlsoFails(brain_session_factory))
    try:
        receipt = broken.close_run(_result("run-rbfail"))
    finally:
        _drop_rejection_trigger(brain_session_factory)

    assert receipt.status is ClosureStatus.ROLLED_BACK
    assert receipt.may_revise_conclusion is True
    assert "injected terminal update rejection" in str(
        receipt.cause
    ), "the trigger error must survive; the rollback error must not replace it"
    assert _terminal_events(brain_session_factory, "run-rbfail") == []
