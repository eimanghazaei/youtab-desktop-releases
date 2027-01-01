"""SCALE-02 unit tests: deep readiness is not-ready when a dependency is down.

Pure-function level: no DB, no event loop, no FastAPI app. These pin the
BN-09 fix — a readiness verdict that actually reflects dependency health,
distinct from the shallow /health liveness — with a PII-free payload shape.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass

import pytest
from app.runtime.readiness import (
    DependencyStatus,
    _not_ready,
    background_tasks_probe,
    database_probe,
    evaluate_readiness,
    memory_outbox_probe,
)


@dataclass
class _Snapshot:
    running: bool = True
    cycles: int = 1
    unresolved_failures: int = 0
    last_error: str | None = None


@dataclass
class _Liveness:
    alive: bool = True
    died: bool = False


def test_database_probe_ready_when_select_ok():
    status = database_probe(lambda: None)
    assert status.ready is True
    assert status.detail == "ok"


def test_database_probe_not_ready_when_connection_down():
    def _down() -> None:
        raise ConnectionError("db url and creds must never appear in payload")

    status = database_probe(_down)
    assert status.ready is False
    # A generic token only — NOT the exception message and NOT its class name.
    # /ready is unauthenticated, so no internal exception text may leak.
    assert status.detail == "error"
    assert "url" not in str(status.as_dict())
    assert "ConnectionError" not in str(status.as_dict())


def test_overall_not_ready_when_any_dependency_down():
    good = DependencyStatus(name="database", ready=True, detail="ok")
    bad = DependencyStatus(name="memory_outbox", ready=False, detail="not-running")
    report = evaluate_readiness([lambda: good, lambda: bad])
    assert report.ready is False
    payload = report.as_dict()
    assert payload["ready"] is False
    assert payload["dependencies"]["memory_outbox"]["ready"] is False
    assert payload["dependencies"]["database"]["ready"] is True


def test_evaluate_readiness_fails_closed_when_no_probes():
    assert evaluate_readiness([]).ready is False


def test_evaluate_readiness_fails_closed_on_raising_probe():
    def _boom() -> DependencyStatus:
        raise RuntimeError("secret")

    report = evaluate_readiness([_boom])
    assert report.ready is False
    assert "secret" not in str(report.as_dict())
    # Generic token only — the exception class name must not leak either.
    assert "RuntimeError" not in str(report.as_dict())
    assert report.dependencies[0].detail == "error"


def _reset_inflight():
    from app.runtime import readiness as R

    R._readiness_inflight = 0


async def test_evaluate_readiness_bounded_returns_report_off_loop(monkeypatch):
    # The bounded helper runs the (blocking) report builder on the dedicated
    # executor and returns it unchanged on success, then releases its slot.
    from app.runtime import readiness as R

    _reset_inflight()
    sentinel = R.ReadinessReport(
        ready=True,
        dependencies=(R.DependencyStatus(name="database", ready=True, detail="ok"),),
    )
    monkeypatch.setattr(R, "build_readiness_report", lambda _app: sentinel)
    report = await R.evaluate_readiness_bounded(object())
    assert report is sentinel
    assert report.ready is True
    # slot released after a completed probe (allow the done-callback to run)
    await asyncio.sleep(0.05)
    assert R._readiness_inflight == 0


async def test_evaluate_readiness_bounded_times_out_to_not_ready(monkeypatch):
    # A hung probe must yield a not-ready verdict (503 upstream), never hang, and
    # must KEEP its in-flight slot until the stuck thread actually finishes.
    import threading

    from app.runtime import readiness as R

    _reset_inflight()
    release = threading.Event()

    def _hang(_app):
        release.wait(5)  # unblocks when the test sets the event

    monkeypatch.setattr(R, "build_readiness_report", _hang)
    monkeypatch.setattr(R, "_READINESS_TIMEOUT_SECONDS", 0.2)
    try:
        report = await R.evaluate_readiness_bounded(object())
        assert report.ready is False
        assert report.dependencies[0].detail == "timeout"
        # The stuck thread still holds its slot (not released on timeout).
        assert R._readiness_inflight == 1
    finally:
        release.set()  # let the thread finish so it releases its slot
        await asyncio.sleep(0.1)
    assert R._readiness_inflight == 0


async def test_evaluate_readiness_bounded_rejects_excess_polls_as_busy(monkeypatch):
    # When the in-flight cap is already reached, a new poll is rejected
    # IMMEDIATELY as not-ready ("busy") and never queues an executor task.
    from app.runtime import readiness as R

    _reset_inflight()

    def _boom(_app):  # must never be reached on the busy path
        raise AssertionError("executor must not be invoked when at capacity")

    monkeypatch.setattr(R, "build_readiness_report", _boom)
    monkeypatch.setattr(R, "_readiness_inflight", R._READINESS_MAX_INFLIGHT)
    report = await R.evaluate_readiness_bounded(object())
    assert report.ready is False
    assert report.dependencies[0].detail == "busy"
    _reset_inflight()


def test_memory_outbox_disabled_is_ready():
    status = memory_outbox_probe(enabled=False, snapshot=None)
    assert status.ready is True
    assert status.detail == "disabled"


def test_memory_outbox_enabled_but_not_started_is_not_ready():
    status = memory_outbox_probe(enabled=True, snapshot=None)
    assert status.ready is False
    assert status.detail == "not-started"


def test_memory_outbox_enabled_and_healthy_is_ready():
    status = memory_outbox_probe(enabled=True, snapshot=_Snapshot())
    assert status.ready is True


def test_memory_outbox_degraded_on_unresolved_failures():
    snap = _Snapshot(unresolved_failures=2)
    status = memory_outbox_probe(enabled=True, snapshot=snap)
    assert status.ready is False
    assert status.detail == "degraded"


def test_memory_outbox_not_ready_when_never_cycled():
    status = memory_outbox_probe(enabled=True, snapshot=_Snapshot(cycles=0))
    assert status.ready is False
    assert status.detail == "no-cycle"


def test_background_tasks_unsupervised_is_ready():
    status = background_tasks_probe({})
    assert status.ready is True
    assert status.detail == "unsupervised"


def test_background_tasks_not_ready_when_a_task_died():
    liveness = {
        "call_scheduler": _Liveness(alive=True, died=False),
        "subscription_renewal": _Liveness(alive=False, died=True),
    }
    status = background_tasks_probe(liveness)
    assert status.ready is False
    assert status.detail == "died"
    assert status.as_dict()["died"] == ["subscription_renewal"]


# --------------------------------------------------------------------------- #
# Full-report state matrix (acceptance item a): success, degraded, timeout,
# busy, exception and partial-dependency, all pinned at the whole-report level
# (not just per-probe) with the same PII-freedom guarantee on every state.
# --------------------------------------------------------------------------- #


def test_full_report_success_when_every_dependency_is_ready():
    good_db = DependencyStatus(name="database", ready=True, detail="ok")
    good_outbox = DependencyStatus(name="memory_outbox", ready=True, detail="disabled")
    good_tasks = DependencyStatus(name="background_tasks", ready=True, detail="unsupervised")
    report = evaluate_readiness([lambda: good_db, lambda: good_outbox, lambda: good_tasks])
    assert report.ready is True
    payload = report.as_dict()
    assert payload == {
        "ready": True,
        "dependencies": {
            "database": {"ready": True, "detail": "ok"},
            "memory_outbox": {"ready": True, "detail": "disabled"},
            "background_tasks": {"ready": True, "detail": "unsupervised"},
        },
    }


def test_full_report_partial_dependency_down_is_overall_not_ready():
    # "Partial" state: most dependencies healthy, exactly one down. The whole
    # report must still fail closed (AND semantics), and the payload must name
    # which dependency is the problem without leaking any detail beyond the
    # bounded token contract.
    good_db = DependencyStatus(name="database", ready=True, detail="ok")
    degraded_outbox = DependencyStatus(
        name="memory_outbox", ready=False, detail="degraded", extra={"unresolved_failures": 3}
    )
    good_tasks = DependencyStatus(
        name="background_tasks", ready=True, detail="ok", extra={"alive": 2}
    )
    report = evaluate_readiness([lambda: good_db, lambda: degraded_outbox, lambda: good_tasks])
    assert report.ready is False
    payload = report.as_dict()
    assert payload["dependencies"]["database"]["ready"] is True
    assert payload["dependencies"]["background_tasks"]["ready"] is True
    assert payload["dependencies"]["memory_outbox"] == {
        "ready": False,
        "detail": "degraded",
        "unresolved_failures": 3,
    }
    # No exception text, no DSN/credential-shaped strings anywhere in the payload.
    dumped = str(payload)
    for forbidden in ("postgresql://", "Traceback", "password", "secret"):
        assert forbidden not in dumped


@pytest.mark.parametrize("state_name", ["timeout", "busy"])
def test_bounded_states_are_bounded_and_pii_free(state_name):
    report = _not_ready(state_name)
    assert report.ready is False
    assert report.dependencies[0].detail == state_name
    payload = report.as_dict()
    dumped = str(payload)
    # Bounded machine token only: no stack trace, no arbitrary-length message.
    assert len(dumped) < 200
    for forbidden in ("Traceback", "Error:", "postgresql://"):
        assert forbidden not in dumped


def test_evaluate_readiness_exception_state_is_bounded_and_pii_free():
    def _raises_with_sensitive_message() -> DependencyStatus:
        raise RuntimeError("postgresql://youtab:hunter2@10.0.0.5:5432/prod is unreachable")

    report = evaluate_readiness([_raises_with_sensitive_message])
    assert report.ready is False
    assert report.dependencies[0].detail == "error"
    dumped = str(report.as_dict())
    assert "hunter2" not in dumped
    assert "postgresql://" not in dumped
    assert "10.0.0.5" not in dumped
    assert len(dumped) < 200


async def test_bounded_readiness_execution_does_not_leak_threads(monkeypatch):
    # Each successful poll spawns one daemon thread and must not leave it (or
    # any accumulation of them) behind once the poll completes. Run many polls
    # sequentially and assert the live thread count returns to baseline —
    # proof the per-poll threads actually terminate rather than piling up.
    from app.runtime import readiness as R

    _reset_inflight()
    monkeypatch.setattr(
        R, "build_readiness_report", lambda _app: R.ReadinessReport(ready=True, dependencies=())
    )
    baseline = threading.active_count()
    for _ in range(25):
        report = await R.evaluate_readiness_bounded(object())
        assert report.ready is True
    # Allow the last daemon thread's release-callback to run.
    await asyncio.sleep(0.1)
    assert threading.active_count() <= baseline + 1
    assert R._readiness_inflight == 0


# --------------------------------------------------------------------------- #
# Greptile P1 (SCALE-02): Thread.start() failure must release the in-flight
# slot it already claimed. Under native-thread exhaustion .start() raises
# RuntimeError, _worker never runs, and its release path is unreachable — so
# without a synchronous release here the slot leaks and, after
# _READINESS_MAX_INFLIGHT such failures, /ready is permanently "busy" even
# after the exhaustion recovers. These pin the fail-closed, exactly-once release.
# --------------------------------------------------------------------------- #


async def test_thread_start_failure_returns_not_ready_and_releases_slot(monkeypatch):
    # (1) Force Thread.start to raise RuntimeError (the CPython message under
    # native-thread exhaustion). The poll must return not-ready, and the
    # in-flight counter must be back to its pre-call baseline (no leak).
    from app.runtime import readiness as R

    _reset_inflight()
    baseline = R._readiness_inflight

    def _boom(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", _boom)
    report = await R.evaluate_readiness_bounded(object())
    assert report.ready is False
    # Bounded, PII-free token — a clear failure detail, never exception text.
    assert report.dependencies[0].detail in {"error", "start_failed"}
    assert "can't start new thread" not in str(report.as_dict())
    # The claimed slot was released synchronously on the failing loop thread.
    assert R._readiness_inflight == baseline


async def test_repeated_start_failures_do_not_permanently_consume_capacity(monkeypatch):
    # (2) More than _READINESS_MAX_INFLIGHT consecutive start-failures must not
    # exhaust capacity: each releases its own slot, so the counter never climbs.
    # After restoring a working Thread.start, a real probe must succeed — proof
    # the readiness endpoint recovers once thread exhaustion clears.
    from app.runtime import readiness as R

    _reset_inflight()
    baseline = R._readiness_inflight

    def _boom(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", _boom)
    for _ in range(R._READINESS_MAX_INFLIGHT + 3):
        report = await R.evaluate_readiness_bounded(object())
        assert report.ready is False
        # Never allowed to accumulate — otherwise we would wedge at "busy".
        assert R._readiness_inflight == baseline
        assert R._readiness_inflight < R._READINESS_MAX_INFLIGHT

    # Recovery: restore normal thread starting and run a genuine probe.
    monkeypatch.undo()
    sentinel = R.ReadinessReport(
        ready=True,
        dependencies=(R.DependencyStatus(name="database", ready=True, detail="ok"),),
    )
    monkeypatch.setattr(R, "build_readiness_report", lambda _app: sentinel)
    report = await R.evaluate_readiness_bounded(object())
    assert report.ready is True
    await asyncio.sleep(0.05)  # let the worker's release-callback run
    assert R._readiness_inflight == baseline


async def test_no_double_release_or_negative_counter_on_success_then_failure(monkeypatch):
    # (3) A successful probe releases its slot exactly once (worker owns it),
    # then a forced start-failure releases exactly once (handler owns it). The
    # counter must return to baseline after each and never dip below zero — a
    # double-release on the failure path would drive it negative.
    from app.runtime import readiness as R

    _reset_inflight()
    baseline = R._readiness_inflight

    sentinel = R.ReadinessReport(ready=True, dependencies=())
    monkeypatch.setattr(R, "build_readiness_report", lambda _app: sentinel)
    ok = await R.evaluate_readiness_bounded(object())
    assert ok.ready is True
    await asyncio.sleep(0.05)
    assert R._readiness_inflight == baseline  # worker released exactly once

    def _boom(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", _boom)
    fail = await R.evaluate_readiness_bounded(object())
    assert fail.ready is False
    assert R._readiness_inflight == baseline  # handler released exactly once
    assert R._readiness_inflight >= 0  # never negative -> no double-release


async def test_interleaved_success_and_start_failure_leave_counter_at_baseline(monkeypatch):
    # (4) A mixed sequence — successes and start-failures interleaved — must net
    # to the baseline counter, proving each path owns exactly one release
    # regardless of ordering.
    from app.runtime import readiness as R

    _reset_inflight()
    baseline = R._readiness_inflight
    real_start = threading.Thread.start

    sentinel = R.ReadinessReport(ready=True, dependencies=())
    monkeypatch.setattr(R, "build_readiness_report", lambda _app: sentinel)

    fail_next = {"value": False}

    def _maybe_boom(self):
        if fail_next["value"]:
            raise RuntimeError("can't start new thread")
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", _maybe_boom)

    # success, failure, success, failure, success
    for should_fail in (False, True, False, True, False):
        fail_next["value"] = should_fail
        report = await R.evaluate_readiness_bounded(object())
        assert report.ready is (not should_fail)
        # Allow a successful poll's release-callback to run before checking.
        await asyncio.sleep(0.02)
        assert R._readiness_inflight == baseline
        assert R._readiness_inflight >= 0

    await asyncio.sleep(0.05)
    assert R._readiness_inflight == baseline


def test_health_and_ready_are_distinct_status_tokens_in_source():
    # /health is shallow liveness; /ready is deep readiness. Guard the two
    # endpoints stay textually distinct in main.py so a future edit cannot
    # quietly collapse them back into one shallow check (the original BN-09).
    import pathlib

    main_source = (pathlib.Path(__file__).resolve().parents[2] / "app" / "main.py").read_text(
        encoding="utf-8"
    )
    assert '@app.get("/health")' in main_source
    assert '@app.get("/ready")' in main_source
    assert "evaluate_readiness_bounded" in main_source
    # /health must not delegate to the deep readiness evaluator — that would
    # silently reintroduce BN-09 (a liveness check answering a readiness
    # question, or vice versa) even though both routes would still exist.
    health_block = main_source.split('@app.get("/health")', 1)[1].split('@app.get("/ready")', 1)[0]
    assert "evaluate_readiness_bounded" not in health_block
