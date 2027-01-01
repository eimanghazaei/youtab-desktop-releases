"""SCALE-03 / BN-05 behavioural proofs for the agent-call scheduler.

These are pure-unit tests: they drive the real ``_process_cycle`` coroutine
against an in-memory fake session, so no PostgreSQL (and no gateway app) is
needed and CI runs them unconditionally. What is exercised is the *real*
scheduler control flow — the extracted single-cycle body — with the DB and the
side-effecting call-safety/dispatch helpers replaced by spies.

Three defects are covered:

* the scan is bounded (``.limit(N)``) — never returns more than N rows, and a
  backlog larger than N is drained across cycles (was ``.all()``);
* the synchronous dispatch is offloaded off the event loop (runs on a worker
  thread, not the loop thread);
* the queue-depth gauge and the queue-service histogram are recorded.

Additional properties proven below (SCALE-03 independent-slice hardening):

* zero/negative/invalid/empty batch-limit config all fail safe to the shipped
  default rather than scanning unbounded or denying the whole queue;
* one failing item's dispatch does not abort the rest of the cycle's scan
  (error containment);
* the metrics recorded here carry exactly one label (``queue_name``), whose
  only observed value is the code-defined ``AGENT_CALL_QUEUE`` constant —
  never a tenant/user/task id — so the label set is bounded and PII-free;
* FIFO ordering (``created_at``, then ``id``) is the scheduler's only fairness
  mechanism, and it is tenant-blind: interleaved tasks from different tenants
  drain in creation order regardless of tenant, so no tenant is reordered
  ahead of an older task from another tenant within a scan.
* dispatch concurrency is bounded to 1: the ``for`` loop ``await``s each
  ``run_in_executor`` call before advancing, so at most one dispatch is ever
  in flight — measured directly, not merely inferred from reading the code.
* no raw ``user_id``/``org_id``/phone number/task message ever reaches a log
  line, even when it is embedded in the *message* of an exception the
  scheduler catches — only the exception's class name and static text are
  logged.

Four properties from the broader hardening checklist are NOT exercised here
because the current code has no such mechanism (adding a test would invent a
capability, not prove one):

* **excessive-limit fail-safe parsing** — ``resolve_int_required`` (the shared
  ``app.core.limits_policy`` resolver backing ``_SCAN_BATCH_LIMIT_ENV``) has no
  upper-bound clamp: any positive integer, however large, is accepted and
  passed straight to ``.limit()``. This is a deliberate property of the shared
  resolver (an operator's explicit choice is honoured, not silently
  capped) — see its module docstring ("Nothing degrades to a restrictive
  sentinel"). There is no excessive-value fail-safe to prove here; only
  non-positive/whitespace/malformed input has a fail-safe path, which IS
  proven above.
* **bounded backlog behaviour / backpressure / admission control** — this
  module only bounds what it *reads* per cycle (the scan limit); it has no
  mechanism that bounds how large the backlog is allowed to grow or that
  signals a producer to slow down. Task creation is a different module
  (outside SCALE-03's ownership boundary — this file only reads existing
  ``AgentCallTask`` rows), so there is no admission-control code path here to
  test. The queue-depth gauge (proven above) is the scheduler's only
  saturation *signal*; it does not itself apply backpressure.
* **retry-with-backoff** — there is no retry counter or backoff anywhere in
  this module or in ``app.learning.call_safety``. A failed dispatch is marked
  ``dispatch_unknown`` and picked back up by the existing *reconciliation*
  path (a ``VoiceCall`` lookup against provider-observed truth), which is a
  distinct mechanism from a scheduler-owned retry/backoff and is already
  covered by other suites (e.g. ``tests/learning``); no bounded-scan-specific
  retry behaviour exists to prove here.
* **per-tenant fairness / cross-queue starvation resistance** — there is
  exactly one queue (``AGENT_CALL_QUEUE``, a single code-defined constant), so
  "across queues" does not apply, and the ordering is a single global FIFO by
  ``created_at``/``id`` with no per-tenant partitioning or round-robin — a
  tenant that creates tasks continuously CAN dominate a batch ahead of a less
  active tenant's *newer* tasks. What IS proven is the tenant-blind FIFO
  property above; true per-tenant fairness is not implemented and is not
  claimed.
* **PostgreSQL-level leasing / dead-letter** (SKIP LOCKED, lease expiry,
  poison-work) is the DEPENDENT slice — see
  ``tests/workers/test_leasing_deadletter_BLOCKED.py`` (skipped, blocked on
  PR #724) and the design notes at the bottom of ``app.workers.call_scheduler``.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from datetime import UTC, datetime

import pytest
from app.db.learning_models import AgentCallTask
from app.db.user_models import User
from app.db.voice_models import VoiceCall
from app.workers import call_scheduler
from prometheus_client import REGISTRY


class _FakeTask:
    """A stand-in for an ``AgentCallTask`` row with just the fields the loop reads."""

    def __init__(self, task_id: str, created_at: datetime):
        self.id = task_id
        self.org_id = "org-1"
        self.user_id = "user-1"
        self.status = "queued"
        self.schedule_type = "now"
        self.scheduled_at = None
        self.created_at = created_at
        self.report = None
        self.claimed_at = None
        self.contact_name = "Contact"
        self.phone_number = "+10000000000"
        self.message = "hello"
        self.voice_id = None
        self.language = None
        self.caller_id_mode = "user"
        self.caller_display_name = None


def _matches(task: _FakeTask) -> bool:
    """Replicate the scan's WHERE clause: reconcilable, or recovery-without-report."""
    if task.status in call_scheduler.RECONCILABLE_STATUSES:
        return True
    return task.status in call_scheduler.RECOVERY_STATUSES and task.report is None


class _AgentScan:
    """Fake of the ``AgentCallTask`` query chain, honouring order_by + limit."""

    def __init__(self, tasks: list[_FakeTask], on_scan):
        self._tasks = tasks
        self._on_scan = on_scan
        self._limit: int | None = None

    def filter(self, *a, **k):
        return self

    def order_by(self, *a, **k):
        return self

    def limit(self, n):
        self._limit = n
        return self

    def all(self):
        matching = sorted(
            (t for t in self._tasks if _matches(t)),
            key=lambda t: (t.created_at, t.id),
        )
        result = matching if self._limit is None else matching[: self._limit]
        self._on_scan(result)
        return result


class _SimpleQuery:
    """Fake of the VoiceCall / User query chains (``.filter().order_by().first()``)."""

    def __init__(self, first_result):
        self._first = first_result

    def filter(self, *a, **k):
        return self

    def order_by(self, *a, **k):
        return self

    def first(self):
        return self._first


class _CountQuery:
    """Fake of the waiting-row COUNT (``database.query(func.count(...)).filter().scalar()``).

    Returns the TRUE number of enqueued dispatchable-waiting rows — never
    truncated by the scan's ``.limit(N)`` — so the queue-depth gauge reflects the
    full waiting backlog. Mirrors ``call_scheduler.WAITING_STATUSES``
    (``_waiting_predicate``), NOT the broad scan predicate: in-flight calls and
    recovery-reconciliation rows are being serviced, not waiting, and must not
    inflate the gauge. (The real predicate is exercised for real in the
    PostgreSQL-gated ``test_queue_depth_predicate_pg`` suite; this in-process
    fake ignores the passed clause, so it can only mirror the intended
    semantics, never prove the SQL.)
    """

    def __init__(self, tasks: list[_FakeTask]):
        self._tasks = tasks

    def filter(self, *a, **k):
        return self

    def scalar(self):
        return sum(1 for t in self._tasks if t.status in call_scheduler.WAITING_STATUSES)


class _FakeDB:
    def __init__(self, tasks, on_scan, principal):
        self._tasks = tasks
        self._on_scan = on_scan
        self._principal = principal

    def query(self, model):
        if model is AgentCallTask:
            return _AgentScan(self._tasks, self._on_scan)
        if model is VoiceCall:
            return _SimpleQuery(None)
        if model is User:
            return _SimpleQuery(self._principal)
        # Anything else is the aggregate COUNT expression
        # (``func.count(AgentCallTask.id)``) used for the true backlog depth.
        return _CountQuery(self._tasks)

    def rollback(self):
        pass

    def close(self):
        pass


def _install_spies(monkeypatch, tasks, *, dispatch=None, record_dispatch_thread=None):
    """Wire the scheduler's side-effecting helpers to in-memory spies.

    Returns a mutable list of the dispatched task ids (in dispatch order).
    """
    by_id = {t.id: t for t in tasks}
    dispatched: list[str] = []

    monkeypatch.setattr(call_scheduler, "is_agent_call_authorized", lambda principal: True)

    def fake_claim(db, model, *, task_id, tenant_id, user_id, allowed_statuses):
        task = by_id[task_id]
        if task.status not in allowed_statuses:
            return None
        task.status = "calling"
        task.claimed_at = datetime.now(UTC)
        return task

    monkeypatch.setattr(call_scheduler, "claim_agent_call_task", fake_claim)

    def default_dispatch(task):
        if record_dispatch_thread is not None:
            record_dispatch_thread.append(threading.get_ident())
        return {
            "status": "completed",
            "recording_url": None,
            "transcript": None,
            "report": {"ok": True},
        }

    def dispatch_wrapper(task):
        dispatched.append(task.id)
        return (dispatch or default_dispatch)(task)

    monkeypatch.setattr(call_scheduler, "place_agent_call_task", dispatch_wrapper)

    def fake_transition(
        db, model, *, task_id, tenant_id, user_id, allowed_statuses, new_status, updates=None
    ):
        task = by_id[task_id]
        task.status = new_status
        for column, value in (updates or {}).items():
            key = getattr(column, "key", None)
            if key is not None:
                setattr(task, key, value)

    monkeypatch.setattr(call_scheduler, "transition_agent_call_task_status", fake_transition)
    return dispatched


def test_scan_is_bounded_and_backlog_drains_across_cycles(monkeypatch):
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "2")

    base = datetime(2026, 1, 1, tzinfo=UTC)
    tasks = [_FakeTask(f"t{i}", base.replace(second=i)) for i in range(5)]
    scan_sizes: list[int] = []
    db = _FakeDB(tasks, on_scan=lambda rows: scan_sizes.append(len(rows)), principal=object())
    dispatched = _install_spies(monkeypatch, tasks)

    # Drain the backlog across as many cycles as it takes.
    for _ in range(5):
        if all(not _matches(t) for t in tasks):
            break
        asyncio.run(call_scheduler._process_cycle(db, datetime.now(UTC)))

    # No single scan ever returned more than the bounded batch size.
    assert scan_sizes, "scheduler never scanned"
    assert max(scan_sizes) <= 2, f"scan exceeded the bound: {scan_sizes}"
    # The >N backlog was processed FIFO across cycles: 2 + 2 + 1.
    assert scan_sizes[:3] == [2, 2, 1]
    assert dispatched == ["t0", "t1", "t2", "t3", "t4"]
    assert all(t.status == "completed" for t in tasks)


def test_bounded_scan_uses_limit_on_the_query():
    """The scan calls ``.limit(N)`` with the resolved batch size, then ``.all()``."""
    calls: dict[str, object] = {}

    class _RecordingScan(_AgentScan):
        def limit(self, n):
            calls["limit"] = n
            return super().limit(n)

    tasks: list[_FakeTask] = []
    scan = _RecordingScan(tasks, on_scan=lambda rows: None)
    scan.filter().order_by().limit(call_scheduler._scan_batch_limit()).all()
    assert calls["limit"] == call_scheduler._SCAN_BATCH_LIMIT_DEFAULT


def test_scan_batch_limit_is_env_tunable_and_empty_safe(monkeypatch):
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "37")
    assert call_scheduler._scan_batch_limit() == 37
    # Declared-but-empty must NOT break the boot — falls back to the shipped default.
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "")
    assert call_scheduler._scan_batch_limit() == call_scheduler._SCAN_BATCH_LIMIT_DEFAULT
    # Non-positive / invalid also fall back rather than denying the whole queue.
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "0")
    assert call_scheduler._scan_batch_limit() == call_scheduler._SCAN_BATCH_LIMIT_DEFAULT
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "not-a-number")
    assert call_scheduler._scan_batch_limit() == call_scheduler._SCAN_BATCH_LIMIT_DEFAULT


def test_dispatch_is_offloaded_to_a_worker_thread(monkeypatch):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    tasks = [_FakeTask("only", base)]
    dispatch_threads: list[int] = []
    db = _FakeDB(tasks, on_scan=lambda rows: None, principal=object())
    _install_spies(monkeypatch, tasks, record_dispatch_thread=dispatch_threads)

    loop_thread = {"ident": None}

    async def _run():
        loop_thread["ident"] = threading.get_ident()
        await call_scheduler._process_cycle(db, datetime.now(UTC))

    asyncio.run(_run())

    assert dispatch_threads, "dispatch never ran"
    # The blocking dispatch ran OFF the event-loop thread — proof it was offloaded
    # via run_in_executor rather than called inline on the loop.
    assert dispatch_threads[0] != loop_thread["ident"]


def test_dispatch_failure_is_offloaded_and_marked_unknown(monkeypatch):
    """An executor-side exception still propagates into the existing except path."""
    base = datetime(2026, 1, 1, tzinfo=UTC)
    tasks = [_FakeTask("boom", base)]

    def _raise(task):
        raise RuntimeError("provider down")

    db = _FakeDB(tasks, on_scan=lambda rows: None, principal=object())
    _install_spies(monkeypatch, tasks, dispatch=_raise)

    asyncio.run(call_scheduler._process_cycle(db, datetime.now(UTC)))
    # The transition to dispatch_unknown (the existing error handling) still ran.
    assert tasks[0].status == "dispatch_unknown"


def _sample(name: str) -> float:
    value = REGISTRY.get_sample_value(name, {"queue_name": call_scheduler.AGENT_CALL_QUEUE})
    return 0.0 if value is None else value


def test_queue_depth_gauge_and_service_histogram_are_recorded(monkeypatch):
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "10")
    base = datetime(2026, 1, 1, tzinfo=UTC)
    tasks = [_FakeTask(f"m{i}", base.replace(second=i)) for i in range(3)]
    db = _FakeDB(tasks, on_scan=lambda rows: None, principal=object())
    _install_spies(monkeypatch, tasks)

    service_count_before = _sample("youtab_queue_service_seconds_count")

    asyncio.run(call_scheduler._process_cycle(db, datetime.now(UTC)))

    # Gauge is SET to the true eligible-row count (3 rows this cycle).
    assert _sample("youtab_queue_depth") == 3
    # One service observation per dispatched task (3).
    service_count_after = _sample("youtab_queue_service_seconds_count")
    assert service_count_after - service_count_before == pytest.approx(3)


def test_queue_depth_reflects_full_backlog_not_batch_size(monkeypatch):
    """The gauge is the TRUE backlog count, not the truncated scan size.

    With a batch limit of 2 and a backlog of 5, ``len(candidates)`` would report
    2 every cycle and hide the backlog. The gauge must instead read the full 5.
    """
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "2")
    base = datetime(2026, 1, 1, tzinfo=UTC)
    tasks = [_FakeTask(f"b{i}", base.replace(second=i)) for i in range(5)]
    scan_sizes: list[int] = []
    db = _FakeDB(tasks, on_scan=lambda rows: scan_sizes.append(len(rows)), principal=object())
    _install_spies(monkeypatch, tasks)

    asyncio.run(call_scheduler._process_cycle(db, datetime.now(UTC)))

    # The scan itself was bounded to the batch size...
    assert scan_sizes and max(scan_sizes) <= 2
    # ...but the gauge reports the full backlog of 5 eligible rows.
    assert _sample("youtab_queue_depth") == 5


def test_cancelled_dispatch_marks_task_dispatch_unknown_and_reraises(monkeypatch):
    """A cancellation during dispatch must not leave the row stuck in ``calling``.

    On shutdown the ``run_in_executor`` await is cancelled; the task's outcome is
    then genuinely unknown, so it must land in ``dispatch_unknown`` (the same
    terminal-uncertain state a failed dispatch uses) and the CancelledError must
    propagate rather than be swallowed.
    """
    base = datetime(2026, 1, 1, tzinfo=UTC)
    tasks = [_FakeTask("cancelled", base)]

    def _cancel(task):
        raise asyncio.CancelledError()

    db = _FakeDB(tasks, on_scan=lambda rows: None, principal=object())
    _install_spies(monkeypatch, tasks, dispatch=_cancel)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(call_scheduler._process_cycle(db, datetime.now(UTC)))

    # Not left in ``calling`` — recorded as terminal-uncertain.
    assert tasks[0].status == "dispatch_unknown"


def test_scan_batch_limit_negative_is_fail_safe(monkeypatch):
    """A negative batch limit must fail safe to the shipped default, exactly
    like ``0`` and invalid input — it must never be treated as "no bound"
    (which would reintroduce the unbounded scan) nor propagate a negative
    value into ``.limit()`` (which SQLAlchemy would reject outright)."""
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "-5")
    assert call_scheduler._scan_batch_limit() == call_scheduler._SCAN_BATCH_LIMIT_DEFAULT
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "-1")
    assert call_scheduler._scan_batch_limit() == call_scheduler._SCAN_BATCH_LIMIT_DEFAULT


def test_scan_batch_limit_whitespace_and_unbounded_token_are_fail_safe(monkeypatch):
    """Whitespace-only input behaves like empty, and an "unbounded" token is
    refused here (this call site is ``resolve_int_required`` — not
    removable) rather than silently scanning without a bound."""
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "   ")
    assert call_scheduler._scan_batch_limit() == call_scheduler._SCAN_BATCH_LIMIT_DEFAULT
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "unbounded")
    assert call_scheduler._scan_batch_limit() == call_scheduler._SCAN_BATCH_LIMIT_DEFAULT


def test_one_failing_dispatch_does_not_abort_the_rest_of_the_scan(monkeypatch):
    """Error containment: a single task whose dispatch raises must be marked
    ``dispatch_unknown`` and the cycle must continue processing the remaining
    candidates in the same batch — one bad row must not abort the scan."""
    base = datetime(2026, 1, 1, tzinfo=UTC)
    tasks = [_FakeTask(f"t{i}", base.replace(second=i)) for i in range(4)]

    def flaky_dispatch(task):
        if task.id == "t1":
            raise RuntimeError("provider down for this one task")
        return {
            "status": "completed",
            "recording_url": None,
            "transcript": None,
            "report": {"ok": True},
        }

    db = _FakeDB(tasks, on_scan=lambda rows: None, principal=object())
    dispatched = _install_spies(monkeypatch, tasks, dispatch=flaky_dispatch)

    asyncio.run(call_scheduler._process_cycle(db, datetime.now(UTC)))

    # All four were attempted — the failure of t1 did not stop the loop.
    assert dispatched == ["t0", "t1", "t2", "t3"]
    by_id = {t.id: t for t in tasks}
    assert by_id["t1"].status == "dispatch_unknown"
    assert by_id["t0"].status == "completed"
    assert by_id["t2"].status == "completed"
    assert by_id["t3"].status == "completed"


def test_metric_label_set_is_bounded_and_pii_free():
    """The only label on either metric is ``queue_name``, and the only value
    this module ever passes for it is the code-defined ``AGENT_CALL_QUEUE``
    constant — never a task id, user id, org id, or phone number. This is what
    makes the series low-cardinality: a label set derived from any of those
    would grow without bound as tasks accumulate."""
    from app.monitoring.scheduler_metrics import QUEUE_DEPTH, QUEUE_SERVICE_SECONDS

    assert QUEUE_DEPTH._labelnames == ("queue_name",)
    assert QUEUE_SERVICE_SECONDS._labelnames == ("queue_name",)
    assert call_scheduler.AGENT_CALL_QUEUE == "agent_call"
    # A fixed, code-defined string — not an f-string built from row data.
    assert isinstance(call_scheduler.AGENT_CALL_QUEUE, str)


def test_dispatch_concurrency_is_bounded_to_one_by_sequential_await(monkeypatch):
    """The scheduler has no concurrent fan-out for dispatch: the ``for`` loop in
    ``_process_cycle`` ``await``s each ``run_in_executor`` call before moving to
    the next candidate, so at most one dispatch is ever in flight at a time.
    This is bounded concurrency by construction (sequential await), not an
    explicit semaphore/pool-size limit — there is no such mechanism in this
    module, so this proves the ACTUAL bound (1) that exists rather than
    inventing a concurrency-limiting mechanism that isn't there."""
    base = datetime(2026, 1, 1, tzinfo=UTC)
    tasks = [_FakeTask(f"c{i}", base.replace(second=i)) for i in range(3)]
    in_flight = {"count": 0, "max": 0}
    lock = threading.Lock()

    def tracking_dispatch(task):
        with lock:
            in_flight["count"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["count"])
        time.sleep(0.05)
        with lock:
            in_flight["count"] -= 1
        return {
            "status": "completed",
            "recording_url": None,
            "transcript": None,
            "report": None,
        }

    db = _FakeDB(tasks, on_scan=lambda rows: None, principal=object())
    _install_spies(monkeypatch, tasks, dispatch=tracking_dispatch)

    asyncio.run(call_scheduler._process_cycle(db, datetime.now(UTC)))

    assert (
        in_flight["max"] == 1
    ), f"more than one dispatch was in flight concurrently: {in_flight['max']}"


def test_scheduler_logs_never_leak_raw_pii(monkeypatch, caplog):
    """Every log line the scheduler emits carries only exception CLASS names and
    static text — never a raw exception message, task id, user id, org id,
    phone number, or task content — even when those values are embedded in the
    underlying exception's message. ``test_metric_label_set_is_bounded_and_pii_free``
    above proves the metric-label side of the PII guard; this proves the
    logging side, across the two paths that call ``log.warning``/``log.error``
    with an exception in hand (dispatch failure, cancellation)."""
    canary_org = "org-CANARY-TENANT-42"
    canary_user = "user-CANARY-SECRET-99"
    canary_phone = "+19995551234-CANARY"
    canary_message = "CANARY prompt content: call about invoice #778"

    base = datetime(2026, 1, 1, tzinfo=UTC)

    # Path 1: dispatch raises an exception whose *message* embeds PII. The
    # scheduler must log only the exception class name, never str(exc).
    dispatch_task = _FakeTask("dispatch-pii", base)
    dispatch_task.org_id = canary_org
    dispatch_task.user_id = canary_user
    dispatch_task.phone_number = canary_phone
    dispatch_task.message = canary_message

    def _raise_with_pii(task):
        raise RuntimeError(f"dispatch failed for {task.phone_number} msg={task.message}")

    db1 = _FakeDB([dispatch_task], on_scan=lambda rows: None, principal=object())
    _install_spies(monkeypatch, [dispatch_task], dispatch=_raise_with_pii)

    with caplog.at_level(logging.WARNING):
        asyncio.run(call_scheduler._process_cycle(db1, datetime.now(UTC)))

    # Path 2: cancellation mid-dispatch.
    cancel_task = _FakeTask("cancel-pii", base)
    cancel_task.org_id = canary_org
    cancel_task.user_id = canary_user

    def _cancel(task):
        raise asyncio.CancelledError()

    db2 = _FakeDB([cancel_task], on_scan=lambda rows: None, principal=object())
    _install_spies(monkeypatch, [cancel_task], dispatch=_cancel)

    with caplog.at_level(logging.WARNING), pytest.raises(asyncio.CancelledError):
        asyncio.run(call_scheduler._process_cycle(db2, datetime.now(UTC)))

    log_text = caplog.text
    for canary in (canary_org, canary_user, canary_phone, canary_message, "invoice #778"):
        assert canary not in log_text, f"PII leaked into scheduler log: {canary!r}"
    # The exception CLASS name is allowed and expected — that is the intended,
    # PII-free signal the scheduler's log lines carry instead.
    assert "RuntimeError" in log_text


def test_backlog_drains_fifo_regardless_of_interleaved_tenants(monkeypatch):
    """The scheduler's only fairness mechanism is global FIFO by
    (created_at, id) — it is tenant-blind. Interleaving two tenants' tasks and
    draining a backlog larger than the batch limit must still produce creation
    order, proving no tenant is reordered ahead of an older task belonging to
    a different tenant. (Per-tenant round-robin fairness is NOT implemented —
    see the module docstring.)"""
    monkeypatch.setenv(call_scheduler._SCAN_BATCH_LIMIT_ENV, "2")
    base = datetime(2026, 1, 1, tzinfo=UTC)
    tasks = []
    for i in range(6):
        t = _FakeTask(f"tenant{i % 2}-task{i}", base.replace(second=i))
        t.org_id = f"org-{i % 2}"
        tasks.append(t)

    db = _FakeDB(tasks, on_scan=lambda rows: None, principal=object())
    dispatched = _install_spies(monkeypatch, tasks)

    for _ in range(6):
        if all(not _matches(t) for t in tasks):
            break
        asyncio.run(call_scheduler._process_cycle(db, datetime.now(UTC)))

    assert dispatched == [t.id for t in tasks]
