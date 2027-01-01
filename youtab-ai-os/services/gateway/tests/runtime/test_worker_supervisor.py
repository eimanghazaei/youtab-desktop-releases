"""SCALE-02 unit tests: task supervision + single-process leader guard.

Pins the BN-04/BN-09 supervision primitives: a died task is detected, a
cancelled task is not mistaken for a fault, and the leader guard prevents a
double-run inside one process. No event loop is required for the pure
liveness/guard tests — the supervisor inspects only
``done``/``cancelled``/``exception``, so a tiny fake stands in for
``asyncio.Task``. ``run_supervised``'s crash-restart and cancellation tests do
need a running loop (they are ``async def``).

The 2-worker no-duplicate-work guarantee against REAL PostgreSQL is exercised
in ``test_two_worker_singleton_pg.py`` in this same directory (skips without a
PostgreSQL DSN) using the ``claim_one_work_item``/``complete_work_item``
primitives this module now exports.
"""

from __future__ import annotations

import asyncio

import pytest
from app.runtime.worker_supervisor import (
    ClaimedWorkItem,
    LeaderGuard,
    WorkerSupervisor,
    claim_one_work_item,
    complete_work_item,
    run_supervised,
    worker_supervision_enabled,
)


class _FakeTask:
    """Stands in for asyncio.Task with just the inspected surface."""

    def __init__(
        self,
        *,
        done: bool = False,
        cancelled: bool = False,
        exception: BaseException | None = None,
    ) -> None:
        self._done = done
        self._cancelled = cancelled
        self._exception = exception

    def done(self) -> bool:
        return self._done

    def cancelled(self) -> bool:
        return self._cancelled

    def exception(self) -> BaseException | None:
        return self._exception


def test_running_task_is_alive_not_died():
    sup = WorkerSupervisor()
    sup.track("call_scheduler", _FakeTask(done=False))
    verdict = sup.liveness()["call_scheduler"]
    assert verdict.alive is True
    assert verdict.died is False
    assert sup.all_alive() is True
    assert sup.any_died() is False


def test_supervisor_detects_a_died_task():
    sup = WorkerSupervisor()
    sup.track("healthy", _FakeTask(done=False))
    sup.track("crashed", _FakeTask(done=True, exception=RuntimeError("boom")))
    verdict = sup.liveness()["crashed"]
    assert verdict.alive is False
    assert verdict.died is True
    # Only the exception type name, never the message.
    assert verdict.exception == "RuntimeError"
    assert "boom" not in str(verdict.as_dict())
    assert sup.all_alive() is False
    assert sup.any_died() is True


def test_cancelled_task_is_not_a_fault():
    sup = WorkerSupervisor()
    sup.track("shutdown", _FakeTask(done=True, cancelled=True))
    verdict = sup.liveness()["shutdown"]
    assert verdict.alive is False
    assert verdict.died is False
    assert sup.any_died() is False


def test_all_alive_false_when_nothing_tracked():
    assert WorkerSupervisor().all_alive() is False


def test_track_is_idempotent_per_name():
    sup = WorkerSupervisor()
    sup.track("w", _FakeTask(done=True, exception=RuntimeError()))
    sup.track("w", _FakeTask(done=False))  # supervised restart hands over new task
    assert sup.liveness()["w"].alive is True
    assert sup.names() == ("w",)


def test_track_rejects_empty_name():
    with pytest.raises(ValueError):
        WorkerSupervisor().track("", _FakeTask())


def test_leader_guard_prevents_double_run():
    guard = LeaderGuard()
    assert guard.try_acquire("call_scheduler") is True
    # Second acquire of the same singleton inside one process must be refused.
    assert guard.try_acquire("call_scheduler") is False
    assert guard.holds("call_scheduler") is True


def test_leader_guard_is_per_name():
    guard = LeaderGuard()
    assert guard.try_acquire("a") is True
    assert guard.try_acquire("b") is True


def test_leader_guard_reacquire_after_release():
    guard = LeaderGuard()
    assert guard.try_acquire("x") is True
    guard.release("x")
    assert guard.try_acquire("x") is True


def test_supervision_flag_default_off(monkeypatch):
    monkeypatch.delenv("GATEWAY_WORKER_SUPERVISION_ENABLED", raising=False)
    assert worker_supervision_enabled() is False


@pytest.mark.parametrize("raw", ["1", "true", "on", "YES"])
def test_supervision_flag_truthy(monkeypatch, raw):
    monkeypatch.setenv("GATEWAY_WORKER_SUPERVISION_ENABLED", raw)
    assert worker_supervision_enabled() is True


def test_supervision_flag_rejects_garbage(monkeypatch):
    monkeypatch.setenv("GATEWAY_WORKER_SUPERVISION_ENABLED", "maybe")
    with pytest.raises(ValueError):
        worker_supervision_enabled()


# --------------------------------------------------------------------------- #
# run_supervised: crash/restart recovery, graceful cancellation, and bounded
# execution (acceptance item b). Real asyncio tasks and a real event loop —
# these need to be async tests, unlike the pure liveness/guard tests above.
# --------------------------------------------------------------------------- #


async def test_run_supervised_starts_and_tracks_the_task_immediately():
    sup = WorkerSupervisor()
    started = asyncio.Event()
    stop = asyncio.Event()

    async def _loop():
        started.set()
        await stop.wait()

    task = asyncio.create_task(run_supervised(sup, "w", _loop))
    await asyncio.wait_for(started.wait(), timeout=2)
    assert sup.liveness()["w"].alive is True
    stop.set()
    await asyncio.wait_for(task, timeout=2)
    # A coroutine that returns normally stops supervision with no restart.
    # (WorkerSupervisor classifies ANY non-cancelled completion of one of
    # these forever-loops as "died" — see TaskLiveness's docstring — so this
    # is still `died=True`, just with `exception=None`; only a cooperative
    # asyncio.CancelledError is the non-died "stopped on purpose" case.)
    assert sup.liveness()["w"].alive is False
    assert sup.liveness()["w"].died is True
    assert sup.liveness()["w"].exception is None


async def test_run_supervised_restarts_a_crashed_task():
    sup = WorkerSupervisor()
    attempts = 0
    succeeded = asyncio.Event()

    async def _flaky():
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise RuntimeError(f"boom {attempts}")
        succeeded.set()
        await asyncio.sleep(10)  # stay alive so the test can observe success

    task = asyncio.create_task(
        run_supervised(sup, "flaky", _flaky, max_restarts=5, backoff_seconds=0.01)
    )
    await asyncio.wait_for(succeeded.wait(), timeout=2)
    assert attempts == 3  # 2 crashes + the successful attempt
    assert sup.liveness()["flaky"].alive is True
    assert sup.liveness()["flaky"].died is False
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)


async def test_run_supervised_gives_up_after_exhausting_restart_budget():
    sup = WorkerSupervisor()
    attempts = 0

    async def _always_crashes():
        nonlocal attempts
        attempts += 1
        raise RuntimeError("always")

    # max_restarts=2 -> 1 initial attempt + 2 restarts = 3 total attempts, then give up.
    await asyncio.wait_for(
        run_supervised(sup, "doomed", _always_crashes, max_restarts=2, backoff_seconds=0.01),
        timeout=2,
    )
    assert attempts == 3
    verdict = sup.liveness()["doomed"]
    assert verdict.alive is False
    assert verdict.died is True
    assert verdict.exception == "RuntimeError"


async def test_run_supervised_cancellation_cancels_and_awaits_the_child_not_abandoned():
    sup = WorkerSupervisor()
    child_cancelled = asyncio.Event()

    async def _loop():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            child_cancelled.set()
            raise

    outer = asyncio.create_task(run_supervised(sup, "cancel-me", _loop))
    await asyncio.sleep(0.05)  # let the child actually start
    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(outer, timeout=2)
    # The child was cancelled and awaited by run_supervised itself, not merely
    # abandoned — proof it actually ran to its cancellation point.
    assert child_cancelled.is_set()
    verdict = sup.liveness()["cancel-me"]
    assert verdict.alive is False
    assert verdict.died is False  # cooperative shutdown, not a crash


async def test_run_supervised_does_not_restart_after_cancellation():
    sup = WorkerSupervisor()
    starts = 0

    async def _loop():
        nonlocal starts
        starts += 1
        await asyncio.sleep(30)

    outer = asyncio.create_task(run_supervised(sup, "no-restart", _loop))
    await asyncio.sleep(0.05)
    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(outer, timeout=2)
    assert starts == 1  # never restarted after the deliberate cancel
    # No lingering task for this name still running in the background.
    await asyncio.sleep(0.05)
    assert sup.liveness()["no-restart"].alive is False


async def test_run_supervised_never_tracks_two_live_tasks_for_one_name():
    # A restart must fully replace the previous (crashed) task before the new
    # one is tracked — ``track`` always holds exactly one entry for "dup", so
    # a restart storm can never grow the supervisor's bookkeeping (proof there
    # is no unbounded queue of tracked tasks per name) and liveness always
    # reflects the CURRENT attempt only, never a stale duplicate.
    sup = WorkerSupervisor()
    attempts = 0

    async def _flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 5:
            raise RuntimeError("boom")
        await asyncio.sleep(10)

    task = asyncio.create_task(
        run_supervised(sup, "dup", _flaky, max_restarts=10, backoff_seconds=0.01)
    )
    for _ in range(100):
        await asyncio.sleep(0.02)
        if attempts >= 5:
            break
    assert attempts == 5
    assert sup.names() == ("dup",)  # exactly one tracked entry, never a growing set
    assert sup.liveness()["dup"].alive is True
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)


# --------------------------------------------------------------------------- #
# Generic atomic-claim primitives (acceptance item c): table-name validation
# is pure and needs no database. The actual duplicate-execution proof against
# real PostgreSQL lives in test_two_worker_singleton_pg.py in this directory.
# --------------------------------------------------------------------------- #


def test_claimed_work_item_is_a_plain_id_and_payload():
    item = ClaimedWorkItem(item_id=7, payload="p")
    assert item.item_id == 7
    assert item.payload == "p"


@pytest.mark.parametrize(
    "bad_table",
    ["work_items; DROP TABLE users;--", "work items", "1work", "", "work-items", "work.items"],
)
def test_claim_one_work_item_rejects_unsafe_table_names(bad_table):
    with pytest.raises(ValueError):
        claim_one_work_item(object(), table=bad_table, worker_id="w1")


@pytest.mark.parametrize(
    "bad_table",
    ["work_items; DROP TABLE users;--", "work items", ""],
)
def test_complete_work_item_rejects_unsafe_table_names(bad_table):
    with pytest.raises(ValueError):
        complete_work_item(object(), table=bad_table, item_id=1, worker_id="w1")


@pytest.mark.parametrize("good_table", ["work_items", "_wi", "scale02_work_items_42"])
def test_valid_table_names_pass_validation(good_table):
    from app.runtime.worker_supervisor import _validated_table

    assert _validated_table(good_table) == good_table
