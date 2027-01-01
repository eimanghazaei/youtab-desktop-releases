"""Leases, heartbeats and reclamation for ``agent_runs``.

ADR 0025 calls "Recovery uses Replay, not Restart" an *invariant*. Nothing
in the code honoured it. A run row went to ``running`` at start and was only
ever moved off it by the same process that put it there, from a ``finally``
block. Kill that process — SIGKILL, OOM, container eviction, node drain, a
deploy that replaces the gateway mid-run — and the row stays ``running``
forever. Nothing can tell an abandoned run from a slow one, nothing can pick
it up, and nothing ever will. That is the hole this module closes.

Three moving parts
------------------
**Lease.** Holding a run means having moved its row into ``running`` with a
compare-and-swap: ``UPDATE ... WHERE id = :id AND status = 'queued'``. The
database decides the winner; ``rowcount`` tells the caller whether it won. Two
workers racing for the same reclaimed run cannot both proceed.

**Heartbeat.** Liveness is ``MAX(brain_agent_run_event.occurred_at)`` for the run.
Every step a run takes writes a row (see :mod:`app.brain.agent_run_ledger`), so ordinary
progress *is* the heartbeat. A step that legitimately runs long — a slow model
call — would otherwise look dead, so :func:`heartbeat` appends an explicit
control row on an interval while it runs.

**Reaper.** :func:`reclaim_abandoned_runs` finds ``running`` rows whose last
sign of life is older than a TTL and returns them to ``queued`` — the status
value the schema has always defaulted to and nothing ever used. A reclaimed
run is *resumable*, and :func:`app.agents.runtime.resume_run_async` resumes it
from its persisted replay high-water mark.

Why no schema change
--------------------
A lease column on ``agent_runs`` would be the textbook shape. It is not
needed: ``status`` supplies the atomic transition, ``brain_agent_run_event``
supplies the timestamps and the ownership history, and
``UNIQUE(run_id, step_idx)`` supplies the fence that stops a zombie writing
over its successor. Migration revision numbers are contended between
concurrent streams in this repo, and a design that needs none cannot collide.

The TTL is not a ceiling
------------------------
It bounds *silence*, not work. A run that heartbeats is never reclaimed, at
any age — asserted directly by
``test_a_heartbeating_run_is_never_reclaimed_however_long_it_runs``. And
reclamation never refuses work: the run goes back to ``queued`` to be
resumed, never to ``failed``. Nothing here caps how long, how much, or how
often.
"""

from __future__ import annotations

import logging
import os
import socket
import uuid
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.agents.db_models import AgentRun
from app.agents.goal_db_models import AgentGoalRun
from app.brain.agent_run_ledger import (
    HEARTBEAT_KIND,
    LEASE_KIND,
    ReplayLog,
    next_replay_step_idx,
)
from app.db.brain_models import BrainAgentRunEventRow
from app.db.database import SessionLocal
from sqlalchemy import func, select
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


LEASE_TTL_SECONDS: int = _env_int("AGENT_RUN_LEASE_TTL_SECONDS", 120)
"""How long a ``running`` row may go without a sign of life before the reaper
treats it as abandoned. Detection threshold, not a work budget — see the
module docstring. Default 120s is four heartbeat intervals, so three
consecutive missed heartbeats do not trigger a reclaim."""

HEARTBEAT_INTERVAL_SECONDS: int = _env_int("AGENT_RUN_HEARTBEAT_SECONDS", 30)
"""Gap between explicit liveness rows while a single step runs long."""

RESUMABLE_STATUSES: frozenset[str] = frozenset({"queued"})
"""Statuses a run can be leased out of. ``running`` is excluded on purpose:
taking a run that another worker may still hold is the reaper's job, and it
does that by first returning the row to ``queued``."""


@dataclass(frozen=True)
class RunLiveness:
    """What the database knows about whether a run still has a worker."""

    run_id: str
    tenant_id: str
    status: str
    last_seen_at: datetime
    age_seconds: float
    replay_rows: int


def worker_identity() -> str:
    """A stable-per-process name for the holder of a lease.

    Host plus PID plus a short random suffix: two processes on one host, or
    the same PID reused after a restart, still get distinct identities, so
    "who held this run" in the lease history is unambiguous.
    """
    return f"{socket.gethostname()}/{os.getpid()}/{uuid.uuid4().hex[:6]}"


def _as_utc(value: datetime | None, *, fallback: datetime) -> datetime:
    if value is None:
        return fallback
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


# ---------------------------------------------------------------------------
# Lease acquisition.
# ---------------------------------------------------------------------------


def acquire_run_lease(
    run_id: str,
    *,
    owner: str,
    session_factory=SessionLocal,
) -> bool:
    """Take ownership of a ``queued`` run. True only for the caller that won.

    The compare-and-swap is the whole mechanism: the ``WHERE status IN
    ('queued')`` predicate is evaluated by the database under the row lock
    the UPDATE takes, so of N concurrent callers exactly one sees
    ``rowcount == 1``. No advisory lock, no separate lease table, no
    read-then-write window for two workers to slip through.

    On success an append-only ``lease`` row records the handover.
    """
    db: Session
    with session_factory() as db:
        # Query.update returns the rowcount as an int. Session.execute of a
        # Core update() is typed to return Result, which has no rowcount, so
        # the type checker cannot see the value this compare-and-swap turns on.
        # synchronize_session=False because the session is discarded straight
        # after: there is nothing loaded in it to keep in step.
        affected = (
            db.query(AgentRun)
            .filter(
                AgentRun.id == run_id,
                AgentRun.status.in_(sorted(RESUMABLE_STATUSES)),
            )
            .update({"status": "running", "finished_at": None}, synchronize_session=False)
        )
        won = affected == 1
        db.commit()
    if not won:
        return False
    _append_control_row(
        run_id,
        kind=LEASE_KIND,
        payload={"event": "lease_acquired", "owner": owner},
        session_factory=session_factory,
    )
    return True


def _append_control_row(
    run_id: str,
    *,
    kind: str,
    payload: dict,
    session_factory=SessionLocal,
) -> bool:
    """Append one control-plane row at the run's current high-water mark.

    Uses a throwaway :class:`ReplayLog` rather than a raw insert so control
    rows go through the same write-through path, the same fence, and the same
    swallow-and-log failure policy as everything else in the log.
    """
    scribe = ReplayLog(
        run_id=run_id,
        session_factory=session_factory,
        start_idx=next_replay_step_idx(run_id, session_factory=session_factory),
        durable=True,
    )
    scribe.append(kind, payload)
    return scribe.unflushed == 0 and not scribe.fenced


# ---------------------------------------------------------------------------
# Heartbeat.
# ---------------------------------------------------------------------------


def heartbeat(
    run_id: str,
    *,
    owner: str,
    replay: ReplayLog | None = None,
    session_factory=SessionLocal,
) -> bool:
    """Assert that ``run_id`` still has a live worker behind it.

    Prefers the run's own :class:`ReplayLog` when given, so the heartbeat
    shares the run's step_idx sequence and the fence applies to it too: a
    zombie that heartbeats after being reclaimed collides and learns it lost.
    """
    if replay is not None:
        before = replay.unflushed
        replay.append(HEARTBEAT_KIND, {"event": "heartbeat", "owner": owner})
        return replay.unflushed == before and not replay.fenced
    return _append_control_row(
        run_id,
        kind=HEARTBEAT_KIND,
        payload={"event": "heartbeat", "owner": owner},
        session_factory=session_factory,
    )


@asynccontextmanager
async def heartbeating(
    run_id: str,
    *,
    owner: str,
    replay: ReplayLog | None = None,
    interval_seconds: float | None = None,
    session_factory=SessionLocal,
):
    """Keep a run visibly alive for the duration of the ``async with`` body.

    Wraps the part of a run that can block for a long time without writing
    anything — the strategy dispatch, i.e. the model calls. Without this, a
    legitimate long step is indistinguishable from a dead worker and the
    reaper would take a run that was making progress.

    The heartbeat task is cancelled and awaited on exit, so it cannot outlive
    the run and write liveness for a worker that has already finished.
    """
    import asyncio

    period = float(interval_seconds if interval_seconds is not None else HEARTBEAT_INTERVAL_SECONDS)

    async def _beat() -> None:
        while True:
            await asyncio.sleep(period)
            try:
                heartbeat(
                    run_id,
                    owner=owner,
                    replay=replay,
                    session_factory=session_factory,
                )
            except Exception as exc:
                # Liveness must never kill a run: a heartbeat failure is logged
                # and swallowed so the guarded body keeps running.
                log.warning("heartbeat failed for run %s: %s", run_id, exc)

    task = asyncio.create_task(_beat())
    try:
        yield
    finally:
        task.cancel()
        # Awaiting a cancelled task re-raises CancelledError (and surfaces any
        # error the beat loop was raising); both are intentionally discarded so
        # teardown of the liveness context can never fail the guarded body.
        with suppress(asyncio.CancelledError, Exception):
            await task


# ---------------------------------------------------------------------------
# Reaper.
# ---------------------------------------------------------------------------


def run_liveness(
    *,
    statuses: frozenset[str] = frozenset({"running"}),
    tenant_id: str | None = None,
    now: datetime | None = None,
    session_factory=SessionLocal,
) -> list[RunLiveness]:
    """Last-sign-of-life for every run in ``statuses``.

    ``last_seen_at`` is the newest replay row for the run, or ``started_at``
    when it has none — a run killed before its first append is as abandoned
    as one killed later, and must not be invisible to the reaper.

    ``tenant_id`` narrows the scan to one tenant. The platform reaper leaves it
    unset and sweeps everything, which is what recovery after a deploy needs;
    it is here so a caller that only has business with one tenant can say so,
    and so tests can be hermetic instead of relying on nobody else having rows.

    The comparison is done in Python rather than SQL: ``GREATEST`` is not
    portable to SQLite (which the unit suite uses), the candidate set is
    ``status = 'running'`` and therefore small, and the aggregate below is
    one grouped query, not one per run.
    """
    at = (now or datetime.now(UTC)).astimezone(UTC)
    db: Session
    with session_factory() as db:
        query = (
            db.query(
                AgentRun.id,
                AgentRun.tenant_id,
                AgentRun.status,
                AgentRun.started_at,
                func.max(BrainAgentRunEventRow.occurred_at).label("last_row_at"),
                func.count(BrainAgentRunEventRow.id).label("replay_rows"),
            )
            .outerjoin(BrainAgentRunEventRow, BrainAgentRunEventRow.run_id == AgentRun.id)
            .filter(AgentRun.status.in_(sorted(statuses)))
            # Goal runs are not this reaper's to reclaim. A verified-goal run
            # (ADR-0042) writes an ``agent_goal_runs`` row under the same id as
            # its ``agent_runs`` shadow, and it has its own in-row lease,
            # heartbeat and crash recovery. Reclaiming its shadow here and
            # resuming it down the legacy path would be a second authority over
            # one run — exactly the competing source of truth this must avoid.
            # The legacy (non-goal) runs this reaper owns have no such sibling.
            .filter(AgentRun.id.not_in(select(AgentGoalRun.id)))
        )
        if tenant_id is not None:
            query = query.filter(AgentRun.tenant_id == tenant_id)
        rows = query.group_by(
            AgentRun.id, AgentRun.tenant_id, AgentRun.status, AgentRun.started_at
        ).all()

    out: list[RunLiveness] = []
    for row in rows:
        started = _as_utc(row.started_at, fallback=at)
        last_seen = _as_utc(row.last_row_at, fallback=started)
        if last_seen < started:
            last_seen = started
        out.append(
            RunLiveness(
                run_id=row.id,
                tenant_id=row.tenant_id,
                status=row.status,
                last_seen_at=last_seen,
                age_seconds=(at - last_seen).total_seconds(),
                replay_rows=int(row.replay_rows or 0),
            )
        )
    return out


def find_abandoned_runs(
    *,
    ttl_seconds: int | None = None,
    tenant_id: str | None = None,
    now: datetime | None = None,
    session_factory=SessionLocal,
) -> list[RunLiveness]:
    """``running`` rows that have gone silent for longer than the TTL."""
    ttl = LEASE_TTL_SECONDS if ttl_seconds is None else ttl_seconds
    at = (now or datetime.now(UTC)).astimezone(UTC)
    cutoff = at - timedelta(seconds=ttl)
    return [
        live
        for live in run_liveness(tenant_id=tenant_id, now=at, session_factory=session_factory)
        if live.last_seen_at <= cutoff
    ]


def reclaim_abandoned_runs(
    *,
    ttl_seconds: int | None = None,
    tenant_id: str | None = None,
    now: datetime | None = None,
    session_factory=SessionLocal,
) -> list[str]:
    """Return abandoned runs to ``queued`` so they can be resumed.

    Never marks a run failed and never drops its work: the run row keeps its
    id, seed, task and budget snapshot, and its replay rows stay on disk.
    ``queued`` is the schema's own default status, so this reclaims into an
    existing state rather than inventing one.

    Each reclaim is its own compare-and-swap against ``status = 'running'``,
    so two reapers running at once cannot both claim the same row, and a run
    that came back to life between the scan and the update is left alone.
    """
    reclaimed: list[str] = []
    at = (now or datetime.now(UTC)).astimezone(UTC)
    for candidate in find_abandoned_runs(
        ttl_seconds=ttl_seconds,
        tenant_id=tenant_id,
        now=at,
        session_factory=session_factory,
    ):
        db: Session
        with session_factory() as db:
            # Same shape as acquire_run_lease: Query.update gives a typed
            # rowcount, which is the value the compare-and-swap turns on.
            affected = (
                db.query(AgentRun)
                .filter(AgentRun.id == candidate.run_id, AgentRun.status == "running")
                .update({"status": "queued", "finished_at": None}, synchronize_session=False)
            )
            won = affected == 1
            db.commit()
        if not won:
            continue
        reclaimed.append(candidate.run_id)
        _append_control_row(
            candidate.run_id,
            kind=LEASE_KIND,
            payload={
                "event": "lease_reclaimed",
                "reason": "heartbeat_expired",
                "silent_for_seconds": round(candidate.age_seconds, 3),
                "reclaimed_to": "queued",
            },
            session_factory=session_factory,
        )
        log.warning(
            "reclaimed abandoned agent run %s (silent %.1fs) to queued for resume",
            candidate.run_id,
            candidate.age_seconds,
        )
    return reclaimed


__all__ = [
    "HEARTBEAT_INTERVAL_SECONDS",
    "LEASE_TTL_SECONDS",
    "RESUMABLE_STATUSES",
    "RunLiveness",
    "acquire_run_lease",
    "find_abandoned_runs",
    "heartbeat",
    "heartbeating",
    "reclaim_abandoned_runs",
    "run_liveness",
    "worker_identity",
]
