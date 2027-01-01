"""SCALE-02: deep readiness, distinct from the shallow ``/health`` liveness.

``/health`` answers "is this process up?" (liveness). ``/ready`` answers "can
this process correctly serve, and are its background dependencies healthy?"
(readiness). Conflating the two is BN-09: a shallow check that returns ``ok``
while a dependency is down lets a broken container stay in rotation.

The evaluation is a pure function of injected probes, so it is unit-testable
without a live database, event loop, or FastAPI app. ``build_readiness_report``
adapts a running gateway's ``app`` to those probes.

Payload contract (PII-free):

    {"ready": bool,
     "dependencies": {
         "<name>": {"ready": bool, "detail": "<short machine token>", ...},
         ...
     }}

``detail`` is a bounded machine token (``"ok"``, ``"error"``, ``"disabled"``,
``"not-started"``, ``"died"``, ``"busy"``, ``"timeout"``, ...) — never a query
string, connection URL, row, exception message, exception class name, or user
data (``/ready`` is unauthenticated).
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DependencyStatus:
    """One dependency's readiness verdict with a bounded, PII-free detail."""

    name: str
    ready: bool
    detail: str
    extra: Mapping[str, object] | None = None

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"ready": self.ready, "detail": self.detail}
        if self.extra:
            payload.update(self.extra)
        return payload


@dataclass(frozen=True, slots=True)
class ReadinessReport:
    ready: bool
    dependencies: tuple[DependencyStatus, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "ready": self.ready,
            "dependencies": {dep.name: dep.as_dict() for dep in self.dependencies},
        }


# A probe returns a DependencyStatus. It must not raise — any failure it wants
# to report is expressed as a not-ready status. ``evaluate_readiness`` still
# guards against a misbehaving probe so one bad probe cannot 500 ``/ready``.
DependencyProbe = Callable[[], DependencyStatus]


def evaluate_readiness(probes: list[DependencyProbe]) -> ReadinessReport:
    """Run every probe and AND their verdicts. A raising probe is not-ready."""

    statuses: list[DependencyStatus] = []
    for probe in probes:
        try:
            statuses.append(probe())
        except Exception:  # a probe should not raise; fail closed if it does.
            # Generic "error" token only — /ready is unauthenticated, so its
            # payload must never carry internal exception text (not even a class
            # name). The dependency name + not-ready flag is the whole contract.
            statuses.append(
                DependencyStatus(
                    name=getattr(probe, "dependency_name", "unknown"),
                    ready=False,
                    detail="error",
                )
            )
    ready = bool(statuses) and all(status.ready for status in statuses)
    return ReadinessReport(ready=ready, dependencies=tuple(statuses))


# --------------------------------------------------------------------------- #
# Concrete probes (each returns a status; none raises out).
# --------------------------------------------------------------------------- #


def database_probe(execute_select_1: Callable[[], None]) -> DependencyStatus:
    """Verdict on real DB connectivity via a caller-supplied ``SELECT 1``."""

    try:
        execute_select_1()
    except Exception:
        # Generic token only — no exception class name/message on the public probe.
        return DependencyStatus(name="database", ready=False, detail="error")
    return DependencyStatus(name="database", ready=True, detail="ok")


def memory_outbox_probe(*, enabled: bool, snapshot: object | None) -> DependencyStatus:
    """Verdict on the memory-outbox worker.

    When the worker is disabled it is not a readiness dependency: it is
    intentionally absent, so the dependency is ``ready`` with ``"disabled"``.
    When enabled it must be running, have completed at least one cycle, and
    carry no unresolved failures — mirroring the existing ``/health`` gate so
    ``/ready`` never contradicts it.
    """

    if not enabled:
        return DependencyStatus(name="memory_outbox", ready=True, detail="disabled")
    if snapshot is None:
        return DependencyStatus(name="memory_outbox", ready=False, detail="not-started")
    running = bool(getattr(snapshot, "running", False))
    cycles = int(getattr(snapshot, "cycles", 0) or 0)
    unresolved = int(getattr(snapshot, "unresolved_failures", 0) or 0)
    last_error = getattr(snapshot, "last_error", None)
    if not running:
        return DependencyStatus(name="memory_outbox", ready=False, detail="not-running")
    if cycles == 0:
        return DependencyStatus(name="memory_outbox", ready=False, detail="no-cycle")
    if unresolved > 0 or last_error is not None:
        return DependencyStatus(
            name="memory_outbox",
            ready=False,
            detail="degraded",
            extra={"unresolved_failures": unresolved},
        )
    return DependencyStatus(name="memory_outbox", ready=True, detail="ok")


def background_tasks_probe(liveness: Mapping[str, object]) -> DependencyStatus:
    """Verdict on supervised background tasks.

    ``liveness`` maps task name -> object exposing ``alive``/``died`` (a
    ``TaskLiveness``). No supervised tasks is ``"unsupervised"`` and ready:
    with supervision off the loops still run in-process exactly as before, so
    their absence from the supervisor must not fail readiness. Any tracked task
    that died makes the process not-ready.
    """

    if not liveness:
        return DependencyStatus(name="background_tasks", ready=True, detail="unsupervised")
    died = [name for name, v in liveness.items() if bool(getattr(v, "died", False))]
    if died:
        return DependencyStatus(
            name="background_tasks",
            ready=False,
            detail="died",
            extra={"died": sorted(died)},
        )
    alive = sum(1 for v in liveness.values() if bool(getattr(v, "alive", False)))
    return DependencyStatus(
        name="background_tasks",
        ready=True,
        detail="ok",
        extra={"alive": alive, "tracked": len(liveness)},
    )


# --------------------------------------------------------------------------- #
# App adapter used by the /ready route. Kept import-light: heavy modules are
# imported lazily so importing this module (e.g. for the unit tests) is cheap.
# --------------------------------------------------------------------------- #


def build_readiness_report(app: object) -> ReadinessReport:
    """Assemble and evaluate the gateway's real readiness dependencies."""

    from app.db.database import SessionLocal
    from app.memory.outbox_worker import memory_outbox_worker_enabled
    from sqlalchemy import text

    def _db_select_1() -> None:
        db = SessionLocal()
        try:
            db.execute(text("SELECT 1"))
        finally:
            db.close()

    def _database() -> DependencyStatus:
        return database_probe(_db_select_1)

    def _memory_outbox() -> DependencyStatus:
        enabled = memory_outbox_worker_enabled()
        worker = getattr(app.state, "memory_outbox_worker", None)  # type: ignore[attr-defined]
        snapshot = worker.snapshot() if worker is not None else None
        return memory_outbox_probe(enabled=enabled, snapshot=snapshot)

    def _background_tasks() -> DependencyStatus:
        supervisor = getattr(app.state, "worker_supervisor", None)  # type: ignore[attr-defined]
        liveness = supervisor.liveness() if supervisor is not None else {}
        return background_tasks_probe(liveness)

    return evaluate_readiness([_database, _memory_outbox, _background_tasks])


# --------------------------------------------------------------------------- #
# Bounded, isolated execution for the /ready route.
# --------------------------------------------------------------------------- #

# Readiness probes do blocking I/O (a DB SELECT 1). Each runs on its OWN daemon
# thread — never the shared default executor — so a slow/hung dependency can
# neither stall the event loop nor starve unrelated offloaded work (chat, usage,
# goal-runtime). Two hard bounds keep a hung dependency safe:
#   * an in-flight CAP: at most _READINESS_MAX_INFLIGHT probes run at once; excess
#     polls are rejected IMMEDIATELY as not-ready ("busy"), never queued, so
#     continued orchestrator polling cannot grow an unbounded thread/task backlog;
#   * a timeout: a stuck probe yields not-ready ("timeout") and KEEPS its slot
#     until its thread actually ends (a sync DB call cannot be cancelled).
# The threads are DAEMON, so a probe still blocked at interpreter shutdown never
# blocks a clean exit — daemon threads are not joined at exit.
_READINESS_TIMEOUT_SECONDS = 5.0
_READINESS_MAX_INFLIGHT = 2
_readiness_inflight = 0


def _release_inflight() -> None:
    global _readiness_inflight
    _readiness_inflight -= 1


def _set_result(future: asyncio.Future, value: ReadinessReport) -> None:
    if not future.done():
        future.set_result(value)


def _not_ready(detail: str) -> ReadinessReport:
    return ReadinessReport(
        ready=False,
        dependencies=(DependencyStatus(name="readiness", ready=False, detail=detail),),
    )


async def evaluate_readiness_bounded(app: object) -> ReadinessReport:
    """Run ``build_readiness_report`` off the event loop on a bounded, daemon
    worker thread. Excess concurrent polls are rejected as not-ready ("busy")
    without queueing; a timeout yields not-ready ("timeout") while the stuck
    thread keeps its slot until it ends and never blocks shutdown (daemon)."""

    global _readiness_inflight
    # Check-and-increment with no await in between -> atomic on the single loop.
    if _readiness_inflight >= _READINESS_MAX_INFLIGHT:
        return _not_ready("busy")
    _readiness_inflight += 1

    loop = asyncio.get_running_loop()
    result_future: asyncio.Future = loop.create_future()

    def _worker() -> None:
        # build_readiness_report already catches probe failures (evaluate_readiness
        # never raises), but stay defensive so a fault becomes not-ready, not an
        # unretrieved future exception on the timeout path.
        try:
            report = build_readiness_report(app)
        except Exception:
            report = _not_ready("error")
        # Bridge back to the loop; release the slot only when this (possibly hung)
        # thread truly ends — never on the awaiter's timeout.
        loop.call_soon_threadsafe(_set_result, result_future, report)
        loop.call_soon_threadsafe(_release_inflight)

    try:
        threading.Thread(target=_worker, name="readiness", daemon=True).start()
    except RuntimeError:
        # Native-thread exhaustion ("can't start new thread"): _worker never
        # runs, so it will never release the slot we just claimed. Release it
        # here EXACTLY ONCE — we are on the event loop thread, so the direct
        # decrement is atomic w.r.t. the loop and cannot double-release (a
        # failed start means the worker's own release path is unreachable).
        _release_inflight()
        return _not_ready("error")
    try:
        return await asyncio.wait_for(
            asyncio.shield(result_future), timeout=_READINESS_TIMEOUT_SECONDS
        )
    except TimeoutError:
        return _not_ready("timeout")


__all__ = [
    "DependencyStatus",
    "ReadinessReport",
    "background_tasks_probe",
    "build_readiness_report",
    "database_probe",
    "evaluate_readiness",
    "evaluate_readiness_bounded",
    "memory_outbox_probe",
]
