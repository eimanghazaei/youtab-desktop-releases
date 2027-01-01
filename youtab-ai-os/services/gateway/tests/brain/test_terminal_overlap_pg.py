"""Deterministic proof that two closures contend inside their transactions.

The sibling barrier tests in ``test_durable_closure.py`` prove that two workers
reached the point immediately before ``close_run``. They do not prove overlap:
once the barrier releases, the scheduler may let worker A take the lock, commit
and return before worker B ever enters the call. Running that five times
repeats the same non-proof five times.

This file proves the thing itself. Worker A is held **inside its transaction,
after acquiring the ``FOR UPDATE`` lock and before writing anything**, by the
injected ``on_locked`` hook. While A is held, worker B enters its own
``close_run`` on a different physical connection and blocks on the same row.
That B is blocked *on A* is read from PostgreSQL itself via
``pg_blocking_pids``, not inferred from a sleep. Only then is A released.

What each test therefore establishes, deterministically:

* the two sessions are distinct PostgreSQL backends (different ``pg_backend_pid``);
* B was inside ``close_run`` and waiting on A's lock while A still held it;
* B made no progress until A finished;
* exactly one terminal event and one coherent terminal conclusion survive;
* no ``step_index`` collision and no unbounded wait.

Everything is bounded: every wait has a deadline and every thread is joined
with a timeout, so a regression that deadlocks fails red rather than hanging.
"""

from __future__ import annotations

import os
import threading
import time

import pytest
from app.brain.contracts import BrainOutcome, BrainRequest, BrainResult, FailureKind, Principal
from app.brain.journal import (
    STEP_RUN_CLOSED,
    BrainJournal,
    ClosureReceipt,
    ClosureStatus,
    TerminalOutcomeConflict,
)
from app.db.brain_models import BrainRun, BrainTraceEventRow
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

_POSTGRES_URL = os.getenv("DATABASE_URL", "")
_IS_POSTGRES = _POSTGRES_URL.startswith(("postgresql://", "postgresql+psycopg2://"))
_SKIP_REASON = (
    "transactional overlap needs real row locks and two physical connections; "
    "SQLite has neither. CI runs this against PostgreSQL."
)

#: Every wait in this file is bounded. A regression that deadlocks must fail,
#: not hang the suite.
_DEADLINE_SECONDS = 20.0
_POLL_SECONDS = 0.02


def _request() -> BrainRequest:
    return BrainRequest(
        request_id="req-overlap",
        principal=Principal(tenant_id="t1", user_id="u1", surface="chat"),
        utterance="do these two overlap?",
        thread_id="thread-1",
    )


def _result(run_id: str, outcome: BrainOutcome) -> BrainResult:
    return BrainResult(
        brain_run_id=run_id,
        outcome=outcome,
        content="answered" if outcome is BrainOutcome.COMPLETED else "",
        failure_kind=FailureKind.ENGINE_UNREACHABLE if outcome is BrainOutcome.FAILED else None,
    )


@pytest.fixture()
def pg_engine():
    """A pooled engine whose sessions get their own physical connections.

    Explicitly not a shared/static pool: the entire point is contention between
    two backends, and a shared connection would serialise them into a single
    transaction where nothing could contend.
    """

    engine = create_engine(_POSTGRES_URL, future=True, pool_size=5, max_overflow=5)
    BrainRun.__table__.create(engine, checkfirst=True)
    BrainTraceEventRow.__table__.create(engine, checkfirst=True)
    yield engine
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM brain_trace_event WHERE brain_run_id LIKE 'ov-%'"))
        conn.execute(text("DELETE FROM brain_run WHERE brain_run_id LIKE 'ov-%'"))
    engine.dispose()


class _PidRecordingFactory:
    """Session factory that records each session's PostgreSQL backend PID.

    The PID is what turns "two sessions" into evidence of "two physical
    connections" — an assertion the test can make instead of an assumption the
    reader has to accept.
    """

    def __init__(self, engine) -> None:
        self._sessionmaker = sessionmaker(bind=engine, future=True)
        self.pids: dict[str, int] = {}
        self._label = "unlabelled"

    def label(self, label: str) -> _PidRecordingFactory:
        self._label = label
        return self

    def __call__(self):
        session = self._sessionmaker()
        pid = session.execute(text("SELECT pg_backend_pid()")).scalar()
        self.pids[self._label] = int(pid)
        return session


def _wait_until(predicate, *, what: str):
    """Poll a real condition to a deadline. Not a sleep-as-evidence.

    The distinction matters: a fixed sleep asserts nothing about what the other
    worker did, while polling an observable database fact and failing at the
    deadline asserts exactly that the fact became true.
    """

    deadline = time.monotonic() + _DEADLINE_SECONDS
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(_POLL_SECONDS)
    raise AssertionError(f"timed out waiting for: {what}")


def _blocking_pids(engine, blocked_pid: int) -> list[int]:
    """Which backends PostgreSQL says are blocking this one, right now."""

    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT unnest(pg_blocking_pids(:pid))"), {"pid": blocked_pid}
        ).fetchall()
    return [int(r[0]) for r in rows]


def _open_run(engine, run_id: str, *, extra_steps: int = 0) -> None:
    journal = BrainJournal(run_id, session_factory=sessionmaker(bind=engine, future=True))
    journal.open_run(_request(), identity_revision=1)
    for i in range(extra_steps):
        journal.append("memory_recalled", {"i": i})


def _run_overlap(
    engine, run_id: str, holder_outcome: BrainOutcome, contender_outcome: BrainOutcome
):
    """Hold A inside its transaction while B contends for the same row.

    Returns ``(holder_result, contender_result, evidence)``. ``evidence``
    carries the two backend PIDs, the pids PostgreSQL reported as blocking B
    while A was held, and whether B was observed to still be waiting at that
    moment.
    """

    holder_factory = _PidRecordingFactory(engine).label("holder")
    contender_factory = _PidRecordingFactory(engine).label("contender")

    lock_held = threading.Event()  # A: "I have the row lock"
    release_holder = threading.Event()  # test: "you may finish"
    contender_started = threading.Event()
    outcomes: dict[str, object] = {}
    evidence: dict[str, object] = {}

    def _hold(_session) -> None:
        # Inside A's transaction, lock acquired, nothing written yet.
        lock_held.set()
        if not release_holder.wait(timeout=_DEADLINE_SECONDS):
            raise AssertionError("holder was never released; the test itself stalled")

    def holder() -> None:
        journal = BrainJournal.attach(run_id, session_factory=holder_factory, on_locked=_hold)
        try:
            outcomes["holder"] = journal.close_run(_result(run_id, holder_outcome))
        except BaseException as exc:  # the loser's error is data
            outcomes["holder"] = exc

    def contender() -> None:
        journal = BrainJournal.attach(run_id, session_factory=contender_factory)
        contender_started.set()
        try:
            outcomes["contender"] = journal.close_run(_result(run_id, contender_outcome))
        except BaseException as exc:
            outcomes["contender"] = exc

    threads = [threading.Thread(target=holder), threading.Thread(target=contender)]
    threads[0].start()

    # 1. A is inside its transaction holding the lock.
    assert lock_held.wait(timeout=_DEADLINE_SECONDS), "holder never acquired the row lock"

    # 2. B enters its own close_run on a different connection.
    threads[1].start()
    assert contender_started.wait(timeout=_DEADLINE_SECONDS)

    # 3. PostgreSQL itself reports that B is blocked, and by whom. This is the
    #    evidence of overlap: B is inside close_run, waiting on the row A holds.
    _wait_until(
        lambda: contender_factory.pids.get("contender") is not None,
        what="the contender's backend pid to be recorded",
    )
    contender_pid = contender_factory.pids["contender"]
    holder_pid = holder_factory.pids["holder"]
    _wait_until(
        lambda: holder_pid in _blocking_pids(engine, contender_pid),
        what="PostgreSQL to report the contender blocked by the holder",
    )
    evidence["holder_pid"] = holder_pid
    evidence["contender_pid"] = contender_pid
    evidence["blocking_pids_while_held"] = _blocking_pids(engine, contender_pid)
    evidence["contender_unfinished_while_held"] = "contender" not in outcomes

    # 4. Only now is A allowed to finish.
    release_holder.set()

    for t in threads:
        t.join(timeout=_DEADLINE_SECONDS + 10)
        assert not t.is_alive(), "a closer never returned; the row lock was not released"

    return outcomes["holder"], outcomes["contender"], evidence


def _terminal_events(engine, run_id: str) -> list[BrainTraceEventRow]:
    factory = sessionmaker(bind=engine, future=True)
    with factory() as db:
        return (
            db.query(BrainTraceEventRow)
            .filter(
                BrainTraceEventRow.brain_run_id == run_id,
                BrainTraceEventRow.step == STEP_RUN_CLOSED,
            )
            .all()
        )


# ---------------------------------------------------------------------------
# The proofs.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)
def test_the_two_closers_use_distinct_physical_connections(pg_engine):
    """Different backend PIDs. Without this, "concurrent" means nothing."""

    _open_run(pg_engine, "ov-pids")
    _, _, evidence = _run_overlap(
        pg_engine, "ov-pids", BrainOutcome.COMPLETED, BrainOutcome.COMPLETED
    )

    assert (
        evidence["holder_pid"] != evidence["contender_pid"]
    ), "both closers ran on the same backend; there was no contention to observe"


@pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)
def test_the_contender_is_blocked_by_the_holder_inside_the_transaction(pg_engine):
    """The overlap itself, read from PostgreSQL rather than assumed."""

    _open_run(pg_engine, "ov-blocked")
    _, _, evidence = _run_overlap(
        pg_engine, "ov-blocked", BrainOutcome.COMPLETED, BrainOutcome.COMPLETED
    )

    assert (
        evidence["holder_pid"] in evidence["blocking_pids_while_held"]
    ), "PostgreSQL did not report the contender as blocked by the holder"
    assert (
        evidence["contender_unfinished_while_held"] is True
    ), "the contender finished before the holder was released — no overlap occurred"


@pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)
def test_overlapping_identical_closers_converge(pg_engine):
    _open_run(pg_engine, "ov-same")
    holder, contender, evidence = _run_overlap(
        pg_engine, "ov-same", BrainOutcome.COMPLETED, BrainOutcome.COMPLETED
    )

    assert isinstance(holder, ClosureReceipt) and isinstance(contender, ClosureReceipt)
    assert holder.status is ClosureStatus.CLOSED
    assert (
        contender.status is ClosureStatus.ALREADY_CLOSED
    ), "the contender must observe the committed conclusion, not write a second one"
    assert evidence["contender_unfinished_while_held"] is True
    assert len(_terminal_events(pg_engine, "ov-same")) == 1


@pytest.mark.skipif(not _IS_POSTGRES, reason=_SKIP_REASON)
@pytest.mark.parametrize(
    ("run_id", "holder_outcome", "contender_outcome", "expected_outcome"),
    [
        ("ov-completed-first", BrainOutcome.COMPLETED, BrainOutcome.FAILED, "completed"),
        ("ov-failed-first", BrainOutcome.FAILED, BrainOutcome.COMPLETED, "failed"),
    ],
)
def test_overlapping_conflicting_closers_preserve_the_holder(
    pg_engine, run_id, holder_outcome, contender_outcome, expected_outcome
):
    """Both orientations, deterministically — the holder always wins.

    Unlike a barrier race, which contender wins is not left to the scheduler:
    the holder has the lock before the contender is even started, so the test
    can assert the winner rather than merely asserting that there is one. Both
    orientations are run so neither outcome is privileged by accident.
    """

    _open_run(pg_engine, run_id, extra_steps=2)
    holder, contender, evidence = _run_overlap(pg_engine, run_id, holder_outcome, contender_outcome)

    assert isinstance(holder, ClosureReceipt) and holder.status is ClosureStatus.CLOSED
    assert isinstance(
        contender, TerminalOutcomeConflict
    ), f"the contender must be told it lost, got {contender!r}"
    assert contender.committed == expected_outcome
    assert contender.attempted == contender_outcome.value

    # The contender did not pass the lock before the holder released it.
    assert evidence["holder_pid"] in evidence["blocking_pids_while_held"]
    assert evidence["contender_unfinished_while_held"] is True

    factory = sessionmaker(bind=pg_engine, future=True)
    with factory() as db:
        row = db.get(BrainRun, run_id)

    # The winner's conclusion is internally consistent: no terminal field from
    # the loser leaked in.
    assert row.outcome == expected_outcome
    if expected_outcome == "completed":
        assert row.failure_kind is None
    else:
        assert row.failure_kind == "engine_unreachable"
    assert row.finished_at is not None

    terminal = _terminal_events(pg_engine, run_id)
    assert len(terminal) == 1
    # The run already had events at 0..2, so a process-local counter would have
    # collided here. The terminal index follows the durable maximum instead.
    assert terminal[0].step_index >= 3
