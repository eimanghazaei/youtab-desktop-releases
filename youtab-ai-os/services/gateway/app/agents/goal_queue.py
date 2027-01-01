"""Transactional Agent continuation outbox and replacement-worker admission."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.agents.goal_contracts import GoalContract
from app.agents.goal_db_models import AgentGoalQueueItem, AgentGoalRun
from app.agents.goal_store import (
    GoalStoreRefused,
    SessionFactory,
    _validate_continuation_queue_binding,
    open_continuation_executor_payload,
)
from app.db.database import SessionLocal
from sqlalchemy import or_, select

log = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class GoalQueueEnvelope:
    queue_id: str
    run_id: str
    tenant_id: str
    user_id: str
    stage_number: int
    worker_id: str
    lease_token: str
    contract: GoalContract
    executor_payload: dict[str, object] | None


GoalQueueHandler = Callable[[GoalQueueEnvelope], Awaitable[object]]


def claim_next_continuation(
    *,
    worker_id: str,
    run_id: str | None = None,
    lease_seconds: int = 30,
    session_factory: SessionFactory = SessionLocal,
) -> GoalQueueEnvelope | None:
    """Lease one due outbox item and independently verify its signed chain."""

    if (
        not 3 <= len(worker_id) <= 128
        or not 5 <= lease_seconds <= 300
        or (run_id is not None and not 3 <= len(run_id) <= 64)
    ):
        raise GoalStoreRefused("continuation_worker_lease_invalid")
    now = _now()
    with session_factory() as db:

        def refuse_item(item: AgentGoalQueueItem) -> None:
            """Quarantine an invalid retained envelope so it cannot poison polling."""

            item.state = "refused"
            item.lease_owner = None
            item.lease_token = None
            item.lease_expires_at = None
            item.completed_at = now
            item.updated_at = now
            db.commit()

        query = select(AgentGoalQueueItem).where(
            or_(
                (
                    (AgentGoalQueueItem.state == "pending")
                    & (AgentGoalQueueItem.available_at <= now)
                ),
                (
                    (AgentGoalQueueItem.state == "leased")
                    & (AgentGoalQueueItem.lease_expires_at <= now)
                ),
            )
        )
        if run_id is not None:
            query = query.where(AgentGoalQueueItem.run_id == run_id)
        item = db.scalar(
            query.order_by(AgentGoalQueueItem.available_at, AgentGoalQueueItem.created_at)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        if item is None:
            return None
        run = db.scalar(
            select(AgentGoalRun)
            .where(
                AgentGoalRun.id == item.run_id,
                AgentGoalRun.tenant_id == item.tenant_id,
                AgentGoalRun.user_id == item.user_id,
            )
            .with_for_update()
        )
        if run is None:
            refuse_item(item)
            raise GoalStoreRefused("continuation_queue_run_missing")
        if run.state in {"succeeded", "failed", "cancelled", "expired", "orphaned"}:
            item.state = "completed"
            item.completed_at = now
            item.lease_owner = None
            item.lease_token = None
            item.lease_expires_at = None
            item.updated_at = now
            db.commit()
            return None
        if run.state == "running":
            if run.lease_expires_at is None or run.lease_expires_at > now:
                return None
            # A replacement process owns the same unresolved stage.  Returning
            # it to queued is recovery, not a new attempt/retry.
            run.state = "queued"
            run.blocked_reason_code = item.reason_code
            run.lease_owner = None
            run.lease_token = None
            run.lease_expires_at = None
            run.heartbeat_at = None
            run.updated_at = now
            run.version += 1
        if run.state != "queued" or run.blocked_reason_code != item.reason_code:
            refuse_item(item)
            raise GoalStoreRefused("continuation_queue_run_state_invalid")

        token = uuid.uuid4().hex
        item.state = "leased"
        item.lease_owner = worker_id
        item.lease_token = token
        item.lease_expires_at = now + timedelta(seconds=lease_seconds)
        item.delivery_attempts = int(item.delivery_attempts) + 1
        item.updated_at = now
        db.flush()
        try:
            _validate_continuation_queue_binding(db, run, worker_id=worker_id)
        except GoalStoreRefused:
            # Retain a bad signed envelope as refused evidence so it cannot
            # poison the head of the durable queue forever.
            refuse_item(item)
            raise
        contract = GoalContract.model_validate_json(
            json.dumps(item.contract_payload, sort_keys=True, separators=(",", ":"))
        )
        payload = open_continuation_executor_payload(item)
        envelope = GoalQueueEnvelope(
            queue_id=str(item.id),
            run_id=str(item.run_id),
            tenant_id=str(item.tenant_id),
            user_id=str(item.user_id),
            stage_number=int(item.stage_number),
            worker_id=worker_id,
            lease_token=token,
            contract=contract,
            executor_payload=payload,
        )
        db.commit()
        return envelope


def complete_continuation(
    envelope: GoalQueueEnvelope,
    *,
    session_factory: SessionFactory = SessionLocal,
) -> None:
    now = _now()
    with session_factory() as db:
        item = db.scalar(
            select(AgentGoalQueueItem)
            .where(
                AgentGoalQueueItem.id == envelope.queue_id,
                AgentGoalQueueItem.run_id == envelope.run_id,
                AgentGoalQueueItem.tenant_id == envelope.tenant_id,
                AgentGoalQueueItem.user_id == envelope.user_id,
            )
            .with_for_update()
        )
        if (
            item is None
            or item.state != "leased"
            or item.lease_owner != envelope.worker_id
            or item.lease_token != envelope.lease_token
        ):
            raise GoalStoreRefused("continuation_queue_completion_lease_invalid")
        item.state = "completed"
        item.lease_owner = None
        item.lease_token = None
        item.lease_expires_at = None
        item.completed_at = now
        item.updated_at = now
        db.commit()


def release_continuation(
    envelope: GoalQueueEnvelope,
    *,
    session_factory: SessionFactory = SessionLocal,
) -> None:
    """Return a normally failed delivery to pending; process death uses expiry."""

    now = _now()
    with session_factory() as db:
        item = db.scalar(
            select(AgentGoalQueueItem)
            .where(AgentGoalQueueItem.id == envelope.queue_id)
            .with_for_update()
        )
        if (
            item is None
            or item.state != "leased"
            or item.lease_owner != envelope.worker_id
            or item.lease_token != envelope.lease_token
        ):
            raise GoalStoreRefused("continuation_queue_release_lease_invalid")
        run = db.get(AgentGoalRun, envelope.run_id)
        if (
            run is not None
            and run.state in {"running", "blocked"}
            and (run.state == "blocked" or run.lease_owner == envelope.worker_id)
        ):
            run.state = "queued"
            run.blocked_reason_code = item.reason_code
            run.lease_owner = None
            run.lease_token = None
            run.lease_expires_at = None
            run.heartbeat_at = None
            run.updated_at = now
            run.version += 1
        item.state = "pending"
        item.lease_owner = None
        item.lease_token = None
        item.lease_expires_at = None
        item.available_at = now
        item.updated_at = now
        db.commit()


class GoalContinuationWorker:
    """Poll durable work; a new process can continue every leased item."""

    def __init__(
        self,
        handler: GoalQueueHandler,
        *,
        worker_id: str,
        run_id: str | None = None,
        session_factory: SessionFactory = SessionLocal,
        poll_seconds: float = 0.5,
    ) -> None:
        self._handler = handler
        self._worker_id = worker_id
        self._run_id = run_id
        self._session_factory = session_factory
        self._poll_seconds = poll_seconds
        self._stop = asyncio.Event()

    async def run_once(self) -> bool:
        envelope = claim_next_continuation(
            worker_id=self._worker_id,
            run_id=self._run_id,
            session_factory=self._session_factory,
        )
        if envelope is None:
            return False
        try:
            await self._handler(envelope)
        except Exception:
            release_continuation(envelope, session_factory=self._session_factory)
            raise
        complete_continuation(envelope, session_factory=self._session_factory)
        return True

    async def run_forever(self) -> None:
        while not self._stop.is_set():
            try:
                handled = await self.run_once()
            except Exception:
                log.exception("Agent continuation delivery failed")
                # A failed synchronous claim has not yielded to the event loop.
                # Wait as on an empty poll so an outage cannot starve HTTP.
                handled = False
            if not handled:
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._stop.wait(), timeout=self._poll_seconds)

    def stop(self) -> None:
        self._stop.set()


__all__ = [
    "GoalContinuationWorker",
    "GoalQueueEnvelope",
    "claim_next_continuation",
    "complete_continuation",
    "release_continuation",
]
