"""Frozen legacy oracle for the replay-equivalence harness (B).

This is a **byte-faithful snapshot** of the retired ``app.agents.replay`` plus
the replay-dependent liveness/lease/reaper logic of ``app.agents.leases`` as
they stood on ``main`` before the Cognitive Ledger convergence. It is
test-only and exists for one reason: to let
:mod:`tests.brain.test_agent_run_ledger_equivalence` compare the production
Ledger implementation against the *original* behaviour even after
``app/agents/replay.py`` has been deleted from production.

Nothing in ``app/`` imports this module (a CI guard enforces that). It is
pinned here so the equivalence proof is a comparison against a fixed reference,
not against live code that could drift with the thing it is meant to check.

It writes to its own table, ``agent_replay_log_oracle`` — structurally
identical to the retired ``agent_replay_log``, and deliberately **without** the
append-only ``BEFORE UPDATE`` trigger the Ledger table carries, so the oracle
reproduces exactly what the legacy plain table did. The zombie fence is the
``UNIQUE(run_id, step_idx)`` index, same as legacy.
"""

from __future__ import annotations

import contextlib
import logging
import os
import socket
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from app.agents.goal_db_models import AgentGoalRun
from app.db.database import Base, SessionLocal
from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Index,
    Integer,
    String,
    func,
    select,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


class _OracleReplayRow(Base):
    """Frozen copy of the retired ``AgentReplayEntry`` (its own table)."""

    __tablename__ = "agent_replay_log_oracle"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String, nullable=False, index=True)
    step_idx = Column(Integer, nullable=False)
    kind = Column(String, nullable=False)
    payload = Column(JSON, default=dict, nullable=False)
    occurred_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (Index("ix_agent_replay_oracle_run_step", "run_id", "step_idx", unique=True),)


# --- frozen app.agents.replay ---------------------------------------------

ReplayKind = str
HEARTBEAT_KIND: ReplayKind = "heartbeat"
LEASE_KIND: ReplayKind = "lease"
CONTROL_REPLAY_KINDS: frozenset[str] = frozenset({HEARTBEAT_KIND, LEASE_KIND})


@dataclass
class ReplayEntry:
    step_idx: int
    kind: ReplayKind
    payload: dict[str, Any]
    occurred_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class ReplayLog:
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

    @property
    def start_idx(self) -> int:
        return self._start_idx

    @property
    def next_idx(self) -> int:
        return self._next_idx

    @property
    def pending(self) -> tuple[ReplayEntry, ...]:
        return tuple(self._pending)

    @property
    def unflushed(self) -> int:
        return len(self._pending)

    def append(self, kind: ReplayKind, payload: dict[str, Any]) -> ReplayEntry:
        entry = ReplayEntry(step_idx=self._next_idx, kind=kind, payload=payload)
        self._next_idx += 1
        self.entries.append(entry)
        self._pending.append(entry)
        if self._durable:
            self._persist(entry)
        return entry

    def flush(self) -> int:
        if not self._pending:
            return 0
        written = 0
        for entry in tuple(self._pending):
            if self._persist(entry):
                written += 1
        return written

    def _persist(self, entry: ReplayEntry) -> bool:
        db: Session
        try:
            with self._session_factory() as db:
                db.add(
                    _OracleReplayRow(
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
            self._drop_pending(entry)
            return False
        except Exception:
            self.write_failures += 1
            return False
        self._drop_pending(entry)
        return True

    def _drop_pending(self, entry: ReplayEntry) -> None:
        with contextlib.suppress(ValueError):
            self._pending.remove(entry)

    def __len__(self) -> int:
        return len(self.entries)


def next_replay_step_idx(run_id: str, *, session_factory=SessionLocal) -> int:
    db: Session
    with session_factory() as db:
        high = (
            db.query(func.max(_OracleReplayRow.step_idx))
            .filter(_OracleReplayRow.run_id == run_id)
            .scalar()
        )
    return 0 if high is None else int(high) + 1


def resume_replay_log(run_id: str, *, session_factory=SessionLocal) -> ReplayLog:
    return ReplayLog(
        run_id=run_id,
        session_factory=session_factory,
        start_idx=next_replay_step_idx(run_id, session_factory=session_factory),
        durable=True,
    )


def load_run_replay(
    run_id: str, *, include_control: bool = False, session_factory=SessionLocal
) -> list[dict[str, Any]]:
    db: Session
    with session_factory() as db:
        query = db.query(_OracleReplayRow).filter(_OracleReplayRow.run_id == run_id)
        if not include_control:
            query = query.filter(_OracleReplayRow.kind.notin_(sorted(CONTROL_REPLAY_KINDS)))
        rows = query.order_by(_OracleReplayRow.step_idx.asc()).all()
        return [
            {
                "step_idx": r.step_idx,
                "kind": r.kind,
                "payload": r.payload,
                "occurred_at": (r.occurred_at or datetime.now(UTC)).isoformat(),
            }
            for r in rows
        ]


# --- frozen app.agents.leases (replay-dependent parts) --------------------

RESUMABLE_STATUSES: frozenset[str] = frozenset({"queued"})


@dataclass(frozen=True)
class RunLiveness:
    run_id: str
    tenant_id: str
    status: str
    last_seen_at: datetime
    age_seconds: float
    replay_rows: int


def worker_identity() -> str:
    return f"{socket.gethostname()}/{os.getpid()}/{uuid.uuid4().hex[:6]}"


def _as_utc(value: datetime | None, *, fallback: datetime) -> datetime:
    if value is None:
        return fallback
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _append_control_row(run_id, *, kind, payload, session_factory=SessionLocal) -> bool:
    scribe = ReplayLog(
        run_id=run_id,
        session_factory=session_factory,
        start_idx=next_replay_step_idx(run_id, session_factory=session_factory),
        durable=True,
    )
    scribe.append(kind, payload)
    return scribe.unflushed == 0 and not scribe.fenced


def acquire_run_lease(run_id: str, *, owner: str, session_factory=SessionLocal) -> bool:
    from app.agents.db_models import AgentRun

    db: Session
    with session_factory() as db:
        affected = (
            db.query(AgentRun)
            .filter(AgentRun.id == run_id, AgentRun.status.in_(sorted(RESUMABLE_STATUSES)))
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


def heartbeat(
    run_id: str, *, owner: str, replay: ReplayLog | None = None, session_factory=SessionLocal
) -> bool:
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


def run_liveness(
    *,
    statuses: frozenset[str] = frozenset({"running"}),
    tenant_id: str | None = None,
    now: datetime | None = None,
    session_factory=SessionLocal,
) -> list[RunLiveness]:
    from app.agents.db_models import AgentRun

    at = (now or datetime.now(UTC)).astimezone(UTC)
    db: Session
    with session_factory() as db:
        query = (
            db.query(
                AgentRun.id,
                AgentRun.tenant_id,
                AgentRun.status,
                AgentRun.started_at,
                func.max(_OracleReplayRow.occurred_at).label("last_row_at"),
                func.count(_OracleReplayRow.id).label("replay_rows"),
            )
            .outerjoin(_OracleReplayRow, _OracleReplayRow.run_id == AgentRun.id)
            .filter(AgentRun.status.in_(sorted(statuses)))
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
    ttl_seconds: int,
    tenant_id: str | None = None,
    now: datetime | None = None,
    session_factory=SessionLocal,
) -> list[RunLiveness]:
    at = (now or datetime.now(UTC)).astimezone(UTC)
    cutoff = at - timedelta(seconds=ttl_seconds)
    return [
        live
        for live in run_liveness(tenant_id=tenant_id, now=at, session_factory=session_factory)
        if live.last_seen_at <= cutoff
    ]


def reclaim_abandoned_runs(
    *,
    ttl_seconds: int,
    tenant_id: str | None = None,
    now: datetime | None = None,
    session_factory=SessionLocal,
) -> list[str]:
    from app.agents.db_models import AgentRun

    reclaimed: list[str] = []
    at = (now or datetime.now(UTC)).astimezone(UTC)
    for candidate in find_abandoned_runs(
        ttl_seconds=ttl_seconds, tenant_id=tenant_id, now=at, session_factory=session_factory
    ):
        db: Session
        with session_factory() as db:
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
    return reclaimed
