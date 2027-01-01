"""Unit tests for the replay log.

The DB write path is exercised in integration tests (it requires Postgres);
here we test the in-memory shape — step indexing, append ordering, length
— that the runtime depends on.
"""

from __future__ import annotations

from app.brain.agent_run_ledger import ReplayLog


class _NullSession:
    """Stand-in session factory for tests that never want to write to a DB.

    The replay log only reaches for ``session_factory`` inside ``flush``;
    these tests don't call flush.
    """

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _RecordingSession(_NullSession):
    added = []

    def add(self, row):
        self.added.append(row)

    def commit(self):
        return None


def test_replay_log_assigns_monotonic_step_indices():
    log = ReplayLog(run_id="r-1", session_factory=_NullSession)
    a = log.append("note", {"x": 1})
    b = log.append("memory_op", {"op": "recall"})
    c = log.append("model_call", {"tokens": 10})
    assert (a.step_idx, b.step_idx, c.step_idx) == (0, 1, 2)


def test_replay_log_preserves_payload():
    log = ReplayLog(run_id="r-1", session_factory=_NullSession)
    payload = {"op": "remember", "kind": "episodic", "tag": "task_incoming"}
    e = log.append("memory_op", payload)
    assert e.payload == payload


def test_replay_log_len():
    log = ReplayLog(run_id="r-1", session_factory=_NullSession)
    for i in range(5):
        log.append("note", {"i": i})
    assert len(log) == 5


def test_resumed_replay_starts_after_prior_entries_and_flushes_each_entry_once():
    _RecordingSession.added = []
    log = ReplayLog(run_id="r-1", session_factory=_RecordingSession, start_idx=3)
    assert log.append("note", {"attempt": 2}).step_idx == 3
    assert log.flush() == 1
    assert log.flush() == 0
    assert log.append("note", {"attempt": 2, "step": 2}).step_idx == 4
    assert log.flush() == 1
    assert [row.step_idx for row in _RecordingSession.added] == [3, 4]


# ---------------------------------------------------------------------------
# Write-through durability — the in-memory half.
#
# ``durable`` is opt-in and defaults to False (the deferred flush the
# verified-goal runtime relies on). The durable legacy-run path constructs the
# log with ``durable=True``; these tests do the same to pin that behaviour. The
# DB half is proved against real Postgres in
# tests/agents/test_durable_replay_and_leases.py and, end to end through a
# SIGKILLed subprocess, in tests/agents/test_durable_kill_and_resume.py.
# ---------------------------------------------------------------------------


class _CountingSession:
    """A session that records adds and commits, and can be made to fail."""

    def __init__(self, *, fail: bool = False) -> None:
        self.added: list[object] = []
        self.commits = 0
        self.fail = fail

    def add(self, obj: object) -> None:
        if self.fail:
            raise RuntimeError("database unreachable")
        self.added.append(obj)

    def commit(self) -> None:
        self.commits += 1

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_append_persists_immediately_when_durable():
    session = _CountingSession()
    log = ReplayLog(run_id="r-wt", session_factory=lambda: session, durable=True)
    log.append("note", {"event": "one"})
    log.append("note", {"event": "two"})
    assert len(session.added) == 2, "each append writes its own row"
    assert session.commits == 2, "each append commits its own transaction"
    assert log.unflushed == 0


def test_flush_is_idempotent_once_everything_is_written():
    session = _CountingSession()
    log = ReplayLog(run_id="r-idem", session_factory=lambda: session, durable=True)
    log.append("note", {"event": "one"})
    assert log.flush() == 0
    assert log.flush() == 0
    assert len(session.added) == 1, "flush must not duplicate a written row"


def test_a_write_failure_never_kills_the_run_and_flush_retries_it():
    """A DB blip must not take the run down with it.

    The entry stays pending so it is not lost, ``write_failures`` records
    that durability was degraded, and a later ``flush`` writes it.
    """
    session = _CountingSession(fail=True)
    log = ReplayLog(run_id="r-blip", session_factory=lambda: session, durable=True)
    log.append("note", {"event": "during the blip"})
    assert log.unflushed == 1
    assert log.write_failures == 1
    assert len(log) == 1, "the entry is still in the in-memory mirror"

    session.fail = False
    assert log.flush() == 1
    assert log.unflushed == 0
    assert len(session.added) == 1


def test_durable_false_is_the_default_and_reproduces_flush_only_behaviour():
    """POSITIVE CONTROL for the write-through change.

    ``durable=False`` is the default, established path: nothing reaches the
    database until ``flush()``. Which is exactly why the pre-durability runtime
    lost everything on the legacy path — ``flush()`` was called from a
    ``finally`` block that a killed worker never reaches. The durable path opts
    in to write-through; this shows what not opting in costs.
    """
    session = _CountingSession()
    log = ReplayLog(run_id="r-old", session_factory=lambda: session)  # default durable=False
    for i in range(5):
        log.append("note", {"i": i})

    # Interrupted here — which a SIGKILLed worker is — and five steps of work
    # have left no trace.
    assert session.added == [], "nothing was written as the run progressed"
    assert log.unflushed == 5

    # Reaching flush() is the only thing that ever made the log durable, and
    # `finally` is not reached by a killed process.
    assert log.flush() == 5
    assert len(session.added) == 5
    assert log.unflushed == 0


def test_a_resumed_log_starts_above_the_high_water_mark():
    session = _CountingSession()
    log = ReplayLog(run_id="r-resume", session_factory=lambda: session, start_idx=7)
    assert log.start_idx == 7
    first = log.append("note", {"event": "after_resume"})
    assert first.step_idx == 7
    assert log.append("note", {}).step_idx == 8
