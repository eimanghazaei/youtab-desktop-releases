"""Cognitive Ledger: the single authority for agent-run replay.

This module is the convergence point for what used to live in
``app.agents.replay``. The Cognitive Ledger (the Brain journal grown up) is
the one authority for durable execution trace; agent runs are a distinct
*domain* from Brain turns (a run is keyed by ``agent_runs.id``, a turn by
``brain_run.brain_run_id``), so their events live in a dedicated Ledger-owned
table — ``brain_agent_run_event`` — rather than being forced into
``brain_trace_event`` (which would demand a synthetic ``brain_run`` row per
agent run and break the hash-chain/anchor invariants those rows carry). One
authority, correct domain modeling: no second replay system, no second store.

Every model call, tool call, memory operation, RNG draw, heartbeat, and lease
transition inside a run appends one row to ``brain_agent_run_event``.

Semantics preserved verbatim from the retired ``app.agents.replay`` (proven by
:mod:`tests.brain.test_agent_run_ledger_equivalence` against a frozen oracle):

- **Append-only.** No edits, no deletes. Forensic-grade.
- **``UNIQUE(run_id, step_idx)`` is the zombie fence.** A superseded worker
  that wakes after its run was reclaimed cannot write over the resumed
  worker's steps; its insert raises and :attr:`ReplayLog.fenced` flips.
- **Write-through durability.** ``durable=True`` persists each
  :meth:`ReplayLog.append` in its own short transaction before returning, so a
  worker killed mid-run (SIGKILL, OOM, eviction, drain) leaves its progress on
  disk. ``MAX(occurred_at)`` per ``run_id`` is only a liveness signal because
  rows land as work happens.
- **``MAX(step_idx) + 1`` is the resume high-water mark.**
- **Control-plane kinds** (heartbeat, lease) are hidden from the trace by
  default so an eval diffing a run against a golden trace never sees liveness
  bookkeeping.

``flush()`` survives as an idempotent retry for entries whose write-through
failed: a DB blip must not kill a run, so :meth:`append` swallows write errors
and keeps the entry pending. Calling it twice writes nothing twice.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.db.brain_models import BrainAgentRunEventRow
from app.db.database import SessionLocal
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


ReplayKind = str  # 'model_call' | 'tool_call' | 'memory_op' | 'rng' | 'note'


HEARTBEAT_KIND: ReplayKind = "heartbeat"
"""A worker asserting "I am still here" while a single step runs long.

Not a step the agent took, so it is control-plane rather than trace (see
:data:`CONTROL_REPLAY_KINDS`). Written by :mod:`app.agents.leases`."""

LEASE_KIND: ReplayKind = "lease"
"""Ownership transitions for a run — acquired, reclaimed by the reaper.
Append-only so "who was holding this and when did it change hands" is
answerable after the fact."""

CONTROL_REPLAY_KINDS: frozenset[str] = frozenset({HEARTBEAT_KIND, LEASE_KIND})
"""Kinds that describe the *worker*, not the agent's reasoning.

:func:`load_run_replay` hides these by default, so the trace its existing
consumers see — ``GET /v1/agents/{name}/runs/{run_id}``, and the eval jobs
that diff a run against a golden trace — is byte-for-byte what it was before
liveness rows existed. Pass ``include_control=True`` to see them."""


class ReplayFenced(RuntimeError):  # noqa: N818 (legacy-compatible public name preserved)
    """This log tried to write a ``(run_id, step_idx)`` somebody else owns.

    Raised nowhere by default — :meth:`ReplayLog.append` records the fact on
    :attr:`ReplayLog.fenced` instead of raising, because the caller is
    usually a strategy in the middle of a step and the useful reaction is
    "stop, you have been superseded", not an exception from a log write.
    Callers that want it fatal check the flag.
    """


@dataclass
class ReplayEntry:
    step_idx: int
    kind: ReplayKind
    payload: dict[str, Any]
    occurred_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class ReplayLog:
    """Replay log for one run, optionally write-through.

    ``start_idx`` is how a resumed run picks up where the dead one stopped:
    :func:`next_replay_step_idx` reads the persisted high-water mark and the
    resumed log continues above it, so the append-only history of a
    kill-and-resume is one contiguous sequence rather than two overlapping
    ones.

    ``durable`` is **opt-in** and defaults to ``False`` — entries accumulate in
    memory and reach Postgres only when :meth:`flush` is called. The
    verified-goal runtime relies on that deferred flush, so the default is left
    exactly as it was.

    ``durable=True`` turns on write-through: every :meth:`append` persists its
    own row in its own short transaction before returning. This is what the
    durable legacy-run path (:mod:`app.agents.leases`,
    :func:`app.agents.runtime.resume_run_async`) needs and asks for explicitly
    — progress has to be on disk as it happens, because a worker killed mid-run
    never reaches ``flush``, and ``MAX(occurred_at)`` per ``run_id`` is only a
    liveness signal if rows land as work is done. It is a durability guarantee,
    not an optimisation.
    """

    def __init__(
        self,
        run_id: str,
        *,
        session_factory=SessionLocal,
        start_idx: int = 0,
        durable: bool = False,
    ) -> None:
        self.run_id = run_id
        self.entries: list[ReplayEntry] = []
        self._session_factory = session_factory
        self._next_idx = start_idx
        self._start_idx = start_idx
        self._durable = durable
        self._pending: list[ReplayEntry] = []
        self.write_failures = 0
        self.fenced = False

    # -- introspection -------------------------------------------------

    @property
    def start_idx(self) -> int:
        """The step_idx this log started at (non-zero when resumed)."""
        return self._start_idx

    @property
    def next_idx(self) -> int:
        """The step_idx the next :meth:`append` will use."""
        return self._next_idx

    @property
    def pending(self) -> tuple[ReplayEntry, ...]:
        """Entries not yet known to be on disk. Empty is the healthy state."""
        return tuple(self._pending)

    @property
    def unflushed(self) -> int:
        return len(self._pending)

    # -- write path ----------------------------------------------------

    def append(self, kind: ReplayKind, payload: dict[str, Any]) -> ReplayEntry:
        """Record one entry and persist it before returning.

        Never raises on a write failure: the entry stays pending and
        :meth:`flush` retries it. A run must not die because the replay log
        could not reach Postgres for a moment.
        """
        entry = ReplayEntry(step_idx=self._next_idx, kind=kind, payload=payload)
        self._next_idx += 1
        self.entries.append(entry)
        self._pending.append(entry)
        if self._durable:
            self._persist(entry)
        return entry

    def flush(self) -> int:
        """Persist entries whose write-through has not yet succeeded.

        Returns the number of rows written by *this* call. Idempotent: a
        second call with nothing pending writes nothing and returns 0.
        """
        if not self._pending:
            return 0
        written = 0
        for entry in tuple(self._pending):
            if self._persist(entry):
                written += 1
        return written

    def _persist(self, entry: ReplayEntry) -> bool:
        """Write one entry in its own transaction. True if the row is on disk.

        A unique-violation means another worker already owns this
        ``(run_id, step_idx)``. The row exists, so the entry stops being
        pending — but :attr:`fenced` records that this log lost the race and
        its view of the run is no longer authoritative.

        Not gated on ``durable``: that flag governs whether :meth:`append`
        calls this, not whether :meth:`flush` can.
        """
        db: Session
        try:
            with self._session_factory() as db:
                db.add(
                    BrainAgentRunEventRow(
                        run_id=self.run_id,
                        step_idx=entry.step_idx,
                        kind=entry.kind,
                        payload=entry.payload,
                        occurred_at=entry.occurred_at,
                    )
                )
                db.commit()
        except IntegrityError:
            self.fenced = True
            log.warning(
                "replay fence: run %s step_idx %s already persisted by another "
                "writer; this worker has been superseded",
                self.run_id,
                entry.step_idx,
            )
            self._drop_pending(entry)
            return False
        except Exception as exc:
            self.write_failures += 1
            log.warning(
                "replay write-through failed for run %s step_idx %s (%s: %s); "
                "entry stays pending for flush()",
                self.run_id,
                entry.step_idx,
                type(exc).__name__,
                exc,
            )
            return False
        self._drop_pending(entry)
        return True

    def _drop_pending(self, entry: ReplayEntry) -> None:
        with contextlib.suppress(ValueError):  # already dropped by an earlier flush
            self._pending.remove(entry)

    def __len__(self) -> int:
        return len(self.entries)


def next_replay_step_idx(run_id: str, *, session_factory=SessionLocal) -> int:
    """The first step_idx not yet used by ``run_id``.

    ``MAX(step_idx) + 1`` over persisted rows, 0 for a run with none. This is
    the resume point: a run reclaimed from a dead worker continues above
    everything that worker managed to get on disk, and the unique index fences
    the dead worker out of the range it already wrote.
    """
    db: Session
    with session_factory() as db:
        high = (
            db.query(func.max(BrainAgentRunEventRow.step_idx))
            .filter(BrainAgentRunEventRow.run_id == run_id)
            .scalar()
        )
    return 0 if high is None else int(high) + 1


def resume_replay_log(run_id: str, *, session_factory=SessionLocal) -> ReplayLog:
    """A write-through :class:`ReplayLog` positioned to continue an interrupted run.

    ``durable=True`` explicitly: a resumed run is the durable path by
    definition, so its progress must land as it happens rather than at a
    ``flush`` a second interruption might again never reach.
    """
    return ReplayLog(
        run_id=run_id,
        session_factory=session_factory,
        start_idx=next_replay_step_idx(run_id, session_factory=session_factory),
        durable=True,
    )


def load_run_replay(
    run_id: str,
    *,
    include_control: bool = False,
    session_factory=SessionLocal,
) -> list[dict[str, Any]]:
    """Return a fully-replayed list of entries for a run.

    Used by ``GET /v1/agents/{name}/runs/{run_id}`` and by eval jobs that
    compare a run's actions against a golden trace.

    Control-plane rows (:data:`CONTROL_REPLAY_KINDS`) are excluded by default
    so heartbeat and lease bookkeeping never shows up in a trace an eval is
    diffing. ``include_control=True`` returns everything, which is what an
    operator debugging "why was this run reclaimed" wants.
    """
    db: Session
    with session_factory() as db:
        query = db.query(BrainAgentRunEventRow).filter(BrainAgentRunEventRow.run_id == run_id)
        if not include_control:
            query = query.filter(BrainAgentRunEventRow.kind.notin_(sorted(CONTROL_REPLAY_KINDS)))
        rows = query.order_by(BrainAgentRunEventRow.step_idx.asc()).all()
        return [
            {
                "step_idx": r.step_idx,
                "kind": r.kind,
                "payload": r.payload,
                "occurred_at": (r.occurred_at or datetime.now(UTC)).isoformat(),
            }
            for r in rows
        ]


__all__ = [
    "CONTROL_REPLAY_KINDS",
    "HEARTBEAT_KIND",
    "LEASE_KIND",
    "ReplayEntry",
    "ReplayFenced",
    "ReplayKind",
    "ReplayLog",
    "load_run_replay",
    "next_replay_step_idx",
    "resume_replay_log",
]
