"""SCALE-02: leader/singleton ownership + background-task supervision.

These are *process-local* lifecycle primitives. They do **not** replace, and
must not be confused with, the per-row claim/lease semantics that already make
the durable queues (``claim_next_continuation``, the call scheduler's row
claims, the subscription-renewal sweep, the memory-outbox drain)
multi-worker-safe. Those decide *which* row a worker may touch across a fleet;
this decides, *inside one process*, whether a given loop is allowed to start
and whether the task carrying it is still alive.

Nothing here polls, sleeps, or launches work on import. A supervisor only holds
references to tasks that startup hands it, and answers liveness questions about
them; a leader guard only flips a single in-process flag. This keeps the module
safe to import from ``/ready`` on the request path.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass

# A background task is an ``asyncio.Task`` in the running gateway, but the
# supervisor never awaits it and only calls ``.done()`` / ``.cancelled()`` /
# ``.exception()``. Typing against a tiny structural protocol keeps the unit
# tests free of an event loop while matching ``asyncio.Task`` exactly.
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    # The claim/complete helpers run inside a transaction the caller opened
    # (``engine.begin() as conn`` in the proof, and any real dispatcher), so the
    # runtime type is a SQLAlchemy ``Connection``. Imported only for typing to
    # keep this module import-cheap on the ``/ready`` request path.
    from sqlalchemy.engine import Connection

log = logging.getLogger(__name__)


@runtime_checkable
class SupervisableTask(Protocol):
    """The subset of ``asyncio.Task`` the supervisor inspects."""

    def done(self) -> bool: ...

    def cancelled(self) -> bool: ...

    def exception(self) -> BaseException | None: ...


@dataclass(frozen=True, slots=True)
class TaskLiveness:
    """PII-free liveness verdict for one tracked background task."""

    name: str
    started: bool
    alive: bool
    died: bool
    # ``exception`` is the *type name* only (e.g. ``"RuntimeError"``), never the
    # message or args, so a readiness payload can name the failure class without
    # leaking user data captured in an exception's string form.
    exception: str | None

    def as_dict(self) -> dict[str, object]:
        return {
            "started": self.started,
            "alive": self.alive,
            "died": self.died,
            "exception": self.exception,
        }


class WorkerSupervisor:
    """Track launched background tasks and answer liveness questions.

    A task is *alive* while it is not done. A task is *died* when it is done
    without having been cancelled cleanly — i.e. it returned early or raised.
    A cancelled task (cooperative shutdown) is neither alive nor died: it was
    stopped on purpose. ``track`` is idempotent per name; re-tracking a name
    replaces the handle (a supervised restart hands over the new task).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, SupervisableTask] = {}

    def track(self, name: str, task: SupervisableTask) -> None:
        if not name:
            raise ValueError("tracked task name must be non-empty")
        with self._lock:
            self._tasks[name] = task

    def names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._tasks)

    def _liveness(self, name: str, task: SupervisableTask) -> TaskLiveness:
        done = task.done()
        if not done:
            return TaskLiveness(name=name, started=True, alive=True, died=False, exception=None)
        if task.cancelled():
            # Cooperative shutdown, not a fault.
            return TaskLiveness(name=name, started=True, alive=False, died=False, exception=None)
        exc = task.exception()
        exc_name = type(exc).__name__ if exc is not None else None
        return TaskLiveness(name=name, started=True, alive=False, died=True, exception=exc_name)

    def liveness(self) -> dict[str, TaskLiveness]:
        with self._lock:
            items = list(self._tasks.items())
        return {name: self._liveness(name, task) for name, task in items}

    def all_alive(self) -> bool:
        """True only when at least one task is tracked and none has died."""

        verdicts = self.liveness()
        if not verdicts:
            return False
        return all(v.alive for v in verdicts.values())

    def any_died(self) -> bool:
        return any(v.died for v in self.liveness().values())


async def run_supervised(
    supervisor: WorkerSupervisor,
    name: str,
    coro_factory: Callable[[], Awaitable[object]],
    *,
    max_restarts: int = 5,
    backoff_seconds: float = 0.05,
) -> None:
    """Run ``coro_factory()`` under supervision, restarting it on a crash.

    Crash/restart recovery (BN-04): if the running coroutine raises, a NEW
    coroutine is started (up to ``max_restarts`` times, with a short backoff)
    and re-tracked under the same ``name`` — so ``/ready`` sees exactly one
    live-or-died task per supervised loop at any instant, never two. The
    restart budget is exhausted once and for all: past it the task is left
    ``died`` for readiness to report, rather than restarting forever and
    masking a persistent fault.

    Cancellation does not abandon or duplicate work: if THIS coroutine (the
    supervising wrapper) is cancelled — the normal shutdown path — the
    in-flight child task is cancelled and awaited before re-raising, so
    shutdown never leaves an orphaned task running and never starts a
    replacement after a deliberate stop. A cooperative return (the coroutine
    finishing on its own) also stops supervision with no restart.
    """

    restarts = 0
    while True:
        task: asyncio.Task = asyncio.ensure_future(coro_factory())
        supervisor.track(name, task)
        try:
            await task
        except asyncio.CancelledError:
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
            raise
        except Exception:
            log.exception("supervised task %r crashed", name)
            if restarts >= max_restarts:
                log.error(
                    "supervised task %r exhausted its restart budget (%d); giving up",
                    name,
                    max_restarts,
                )
                return
            restarts += 1
            await asyncio.sleep(backoff_seconds)
            continue
        else:
            return


class LeaderGuard:
    """A single-process singleton guard for a named background loop.

    ``try_acquire`` succeeds exactly once per name for the life of the guard;
    every later call for the same name returns ``False``. This prevents a loop
    from being started twice inside one process (e.g. a double ``startup`` on
    reload, or two code paths both trying to own the same singleton). It is not
    a distributed lock — cross-process singleton ownership is enforced by the
    durable per-row leases, which this does not touch.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: set[str] = set()

    def try_acquire(self, name: str) -> bool:
        if not name:
            raise ValueError("leader name must be non-empty")
        with self._lock:
            if name in self._held:
                return False
            self._held.add(name)
            return True

    def holds(self, name: str) -> bool:
        with self._lock:
            return name in self._held

    def release(self, name: str) -> None:
        with self._lock:
            self._held.discard(name)


# --------------------------------------------------------------------------- #
# Cross-process singleton work claim (SCALE-02 2-worker duplicate-execution
# proof). This is the same shape as the existing durable-queue claims this
# module's docstring names (``claim_next_continuation``, the outbox drain's
# ``FOR UPDATE SKIP LOCKED``): atomic claim + lease-based crash recovery. It is
# generic over the table so it needs no migration of its own — any
# caller-owned table with the five columns below (existing or, for tests, an
# ad hoc throwaway one) can use it. A strict identifier check keeps ``table``
# safe to interpolate: it is a caller-chosen name, never end-user input, but
# the check still fails closed on anything that is not a plain identifier.
_TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validated_table(table: str) -> str:
    if not _TABLE_NAME_RE.match(table):
        raise ValueError(f"invalid work-item table name: {table!r}")
    return table


@dataclass(frozen=True, slots=True)
class ClaimedWorkItem:
    """One row claimed from a work-item table (id + opaque payload)."""

    item_id: int
    payload: str | None


def claim_one_work_item(
    conn: Connection,
    *,
    table: str,
    worker_id: str,
    lease_seconds: float = 60.0,
) -> ClaimedWorkItem | None:
    """Atomically claim one unfinished row, or ``None`` if none is claimable.

    Required table shape: ``id`` (PK), ``payload`` (text, nullable),
    ``claimed_by`` (text, nullable), ``claimed_at`` (timestamptz, nullable),
    ``completed_at`` (timestamptz, nullable). ``conn`` is a SQLAlchemy
    ``Connection``/``Session`` already inside a transaction the caller
    controls (commit/rollback is the caller's responsibility, matching every
    other ``FOR UPDATE SKIP LOCKED`` claim in this codebase).

    Two safety properties, both load-bearing for the no-duplicate-work proof:

    * ``FOR UPDATE SKIP LOCKED`` means two connections racing this query never
      see the same row — one gets it, the other moves on to the next
      unclaimed row (or ``None``). This is what makes concurrent claiming
      singleton-safe across genuinely distinct PostgreSQL backends.
    * A claim older than ``lease_seconds`` and still incomplete is treated as
      abandoned (the claiming worker crashed before completing it) and
      becomes claimable again — crash/restart recovery for work, not just
      for the in-process task supervision above.
    """

    from sqlalchemy import text

    # table is validated above (strict identifier regex) before interpolation,
    # not end-user input; PostgreSQL has no bind-parameter syntax for a table
    # name, so this is the same pattern every other claim in this codebase
    # uses. noqa: S608 x2 below.
    tbl = _validated_table(table)
    row = conn.execute(
        text(
            f"""
            SELECT id, payload FROM {tbl}
            WHERE completed_at IS NULL
              AND (claimed_at IS NULL OR claimed_at < now() - make_interval(secs => :lease))
            ORDER BY id
            FOR UPDATE SKIP LOCKED
            LIMIT 1
            """  # noqa: S608
        ),
        {"lease": lease_seconds},
    ).first()
    if row is None:
        return None
    conn.execute(
        text(f"UPDATE {tbl} SET claimed_by = :wid, claimed_at = now() WHERE id = :id"),  # noqa: S608
        {"wid": worker_id, "id": row.id},
    )
    return ClaimedWorkItem(item_id=row.id, payload=row.payload)


def complete_work_item(
    conn: Connection,
    *,
    table: str,
    item_id: int,
    worker_id: str,
) -> bool:
    """Mark a claimed item completed. ``False`` means it was already completed —
    i.e. this call WOULD have been a duplicate execution, caught rather than
    silently allowed, because the guard is ``completed_at IS NULL`` in the same
    atomic ``UPDATE``."""

    from sqlalchemy import text

    # table is validated (strict identifier regex) before interpolation; see
    # claim_one_work_item's comment above — same pattern, same reasoning.
    tbl = _validated_table(table)
    stmt = f"UPDATE {tbl} SET completed_at = now(), completed_by = :wid WHERE id = :id AND completed_at IS NULL"  # noqa: S608
    result = conn.execute(text(stmt), {"wid": worker_id, "id": item_id})
    return result.rowcount == 1


def worker_supervision_enabled() -> bool:
    """Explicit opt-in switch; default OFF preserves current in-process launch.

    When unset/false the gateway launches its four loops exactly as before and
    the supervisor merely observes whatever startup chooses to hand it. Only an
    explicit truthy value opts a deployment into supervised launch. Invalid
    values fail loudly rather than being silently treated as off.
    """

    import os

    raw = os.getenv("GATEWAY_WORKER_SUPERVISION_ENABLED", "0").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError("GATEWAY_WORKER_SUPERVISION_ENABLED must be a boolean")


def get_worker_supervisor(app: object) -> WorkerSupervisor:
    """Return the process supervisor stored on ``app.state``, creating once."""

    state = app.state  # type: ignore[attr-defined]
    supervisor = getattr(state, "worker_supervisor", None)
    if supervisor is None:
        supervisor = WorkerSupervisor()
        state.worker_supervisor = supervisor
    return supervisor


__all__ = [
    "ClaimedWorkItem",
    "LeaderGuard",
    "SupervisableTask",
    "TaskLiveness",
    "WorkerSupervisor",
    "claim_one_work_item",
    "complete_work_item",
    "get_worker_supervisor",
    "run_supervised",
    "worker_supervision_enabled",
]
