"""Least-privilege propagation of durable claim-erasure events (ADR-0068 §5.9).

The canonical source-forget transaction records one durable
:class:`~app.memory_claims.models.MemoryClaimErasureEvent` atomically with the
forget (:func:`app.memory_claims.write_hook.enqueue_source_erasure`). This worker
is the *maintenance* arm the Owner mandated: it runs under the restricted
``youtab_memory_maintenance`` role — the only role permitted to move claim
authority state to ERASED — and propagates each PENDING event across the claim
substrate via :func:`app.memory_claims.erasure.erase_source` (jobs, assertions,
authority/lifecycle records, embedding jobs, projection-delete intents), then
sweeps semantic facts whose last valid provenance has disappeared.

Erasure is durable and idempotent, so it can never be lost to a crash and always
wins its races:

* the event is leased with ``FOR UPDATE SKIP LOCKED``; a crashed worker's lease
  expires and the still-PENDING event is reclaimed and retried;
* :func:`erase_source` erases assertions/jobs *unconditionally by primary key*,
  so a concurrent embedding write (a conditional ``WHERE effective_state =
  'active'`` update) either finds nothing to update after the erase commits, or
  is overwritten to NULL by it — an erased assertion can never regain an
  embedding, and an ERASED job can never be marked completed or rescheduled;
* the event is marked DELIVERED only after a re-scan proves no non-erased job or
  assertion for the source remains; otherwise it stays PENDING for retry, so the
  worker never reports a false completion.

The ordinary Memory Runtime role is never widened by this: it only ever INSERTs a
request row. This worker holds the erasure authority, in its own process.
"""

from __future__ import annotations

import dataclasses
import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, or_, select

from . import config
from .enums import AssertionState, JobState, OutboxState
from .erasure import erase_source
from .models import (
    MemoryClaimAssertion,
    MemoryClaimErasureEvent,
    MemoryClaimExtractionJob,
)
from .scope import ClaimScope

logger = logging.getLogger(__name__)

#: Policy epoch stamped on the authority/lifecycle records erasure appends.
_ERASURE_POLICY_EPOCH = "erasure"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ClaimErasureWorker:
    """Drains PENDING erasure events under the maintenance role."""

    def __init__(self, session_factory, *, worker_id: str | None = None):
        self._session_factory = session_factory
        self._worker_id = worker_id or f"claim-erase-{uuid.uuid4().hex[:8]}"

    def claim_one(self) -> str | None:
        """Lease one claimable PENDING event. Deterministic order; crash-safe."""

        limits = config.limits()
        now = _now()
        with self._session_factory() as db:
            query = (
                select(MemoryClaimErasureEvent)
                .where(
                    MemoryClaimErasureEvent.state == OutboxState.PENDING.value,
                    or_(
                        MemoryClaimErasureEvent.next_retry_at.is_(None),
                        MemoryClaimErasureEvent.next_retry_at <= now,
                    ),
                    or_(
                        MemoryClaimErasureEvent.lease_expires_at.is_(None),
                        MemoryClaimErasureEvent.lease_expires_at <= now,
                    ),
                )
                .order_by(MemoryClaimErasureEvent.created_at)
                .limit(1)
            )
            if db.bind.dialect.name == "postgresql":
                query = query.with_for_update(skip_locked=True)
            event = db.scalars(query).first()
            if event is None:
                return None
            event.lease_owner = self._worker_id
            event.lease_expires_at = now + timedelta(seconds=limits.lease_seconds)
            event.attempts = int(event.attempts) + 1
            erasure_id = str(event.erasure_id)
            db.commit()
            return erasure_id

    def _lease_held(self, event: MemoryClaimErasureEvent, now: datetime) -> bool:
        """True only if THIS worker holds a PENDING event on an UNEXPIRED lease.

        Checking state + owner is not enough: a lease past ``lease_expires_at`` is
        eligible for reclamation, so a worker that resumed after its own lease
        expired must not run ``erase_source`` — even before a replacement has
        reclaimed the event and changed the owner — or it could commit authority,
        lifecycle and projection-delete effects concurrently with a reclaiming
        worker, duplicating or reordering immutable records. The stale worker
        yields; the still-PENDING event is re-leased and run by a worker holding a
        valid lease (``erase_source`` is idempotent). Mirrors the extraction
        worker's ``_lease_held``.
        """

        if event.state != OutboxState.PENDING.value or event.lease_owner != self._worker_id:
            return False
        expires = event.lease_expires_at
        if expires is None:
            return False
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        return bool(expires > now)

    def process_one(self) -> str | None:
        erasure_id = self.claim_one()
        if erasure_id is None:
            return None

        limits = config.limits()
        with self._session_factory() as db:
            # Lock the event FOR UPDATE and prove THIS worker still holds a VALID
            # lease (PENDING + owned-by-me + UNEXPIRED). If our lease expired (the
            # event is now eligible for reclamation) or another worker reclaimed it
            # between claim_one and here, we yield without writing; proceeding would
            # run erase_source concurrently with the reclaiming worker and append
            # duplicate authority decisions, lifecycle events and projection-delete
            # rows.
            lock = db.bind is not None and db.bind.dialect.name == "postgresql"
            event = db.get(MemoryClaimErasureEvent, erasure_id, with_for_update=lock)
            if event is None:  # pragma: no cover - lease guarantees presence
                return erasure_id
            if not self._lease_held(event, _now()):
                # Delivered/DEAD, reclaimed by another worker, or our lease expired.
                db.rollback()
                return erasure_id
            scope = ClaimScope(
                tenant_id=event.tenant_id,
                user_id=event.user_id,
                workspace_id=event.workspace_id,
                agent_id=event.agent_id,
                memory_domain=event.memory_domain,
            )
            source_memory_id = event.source_memory_id
            reason = event.reason or "source_erased"

            try:
                report = erase_source(
                    db,
                    scope=scope,
                    source_memory_id=source_memory_id,
                    policy_epoch=_ERASURE_POLICY_EPOCH,
                    reason=reason,
                )
                # After erasing (unconditionally by PK), any non-erased job or
                # assertion still bound to this source means a concurrent
                # activation slipped in; leave the event PENDING so a later pass
                # sweeps it. The re-scan runs in the same tx, so it observes our
                # own erase and any write that committed before it.
                remaining = self._remaining_unerased(db, scope=scope, source=source_memory_id)
                complete = bool(report.complete) and remaining == 0
                if complete:
                    event.state = OutboxState.DELIVERED.value
                    event.propagated_at = _now()
                    event.last_error = None
                else:
                    self._defer(event, limits, note=f"incomplete: {remaining} unerased")
                event.report = _report_dict(report, remaining=remaining)
                event.lease_owner = None
                event.lease_expires_at = None
                db.commit()
            except Exception as error:  # noqa: BLE001 - a failed propagation must retry, not lose the event
                db.rollback()
                self._fail(erasure_id, limits, reason=str(error))
        return erasure_id

    def _remaining_unerased(self, db, *, scope: ClaimScope, source: str) -> int:
        jobs = db.scalar(
            select(func.count())
            .select_from(MemoryClaimExtractionJob)
            .where(
                MemoryClaimExtractionJob.tenant_id == scope.tenant_id,
                MemoryClaimExtractionJob.source_memory_id == source,
                # erase_source moves *every* job for the source to ERASED, so any
                # non-ERASED job here is one that was created after our snapshot.
                MemoryClaimExtractionJob.state != JobState.ERASED.value,
            )
        )
        assertions = db.scalar(
            select(func.count())
            .select_from(MemoryClaimAssertion)
            .where(
                MemoryClaimAssertion.tenant_id == scope.tenant_id,
                MemoryClaimAssertion.source_memory_id == source,
                MemoryClaimAssertion.effective_state != AssertionState.ERASED.value,
            )
        )
        return int(jobs or 0) + int(assertions or 0)

    def _defer(self, event: MemoryClaimErasureEvent, limits, *, note: str) -> None:
        """Keep an incomplete erasure event PENDING with capped backoff — forever.

        Erasure is a privacy guarantee, so a repeatedly-failing propagation must
        NEVER be dead-lettered into a state the leasing query skips: that would
        leave source-derived claims/projections live with no automated recovery.
        The event stays PENDING and reclaimable, retried at a capped interval so it
        keeps trying until it converges; past the ordinary attempt bound it also
        emits an escalating error so the stuck erasure is loud and monitorable.
        """

        delay = min(600, 5 * (2 ** min(int(event.attempts), 12)))
        event.next_retry_at = _now() + timedelta(seconds=delay)
        event.last_error = note
        if int(event.attempts) >= int(limits.max_attempts):
            logger.error(
                "memory_claims: erasure %s still incomplete after %s attempts (%s); "
                "retrying every %ss — an erasure is never abandoned",
                event.erasure_id,
                event.attempts,
                note,
                delay,
            )

    def _fail(self, erasure_id: str, limits, *, reason: str) -> None:
        # Same lease discipline as the success path: only the worker that still
        # holds a VALID lease may defer the event and clear the lease. Re-lock FOR
        # UPDATE and re-prove ``_lease_held`` first — otherwise, if another worker
        # reclaimed the event after our (untransacted) erase_source failed, we would
        # clear THAT worker's valid lease, stranding it (its ownership check then
        # fails) and delaying the privacy-critical erasure until the deferred retry.
        with self._session_factory() as db:
            lock = db.bind is not None and db.bind.dialect.name == "postgresql"
            event = db.get(MemoryClaimErasureEvent, erasure_id, with_for_update=lock)
            if event is None or not self._lease_held(event, _now()):
                # Not ours anymore (reclaimed, delivered, or our lease expired):
                # leave the event untouched so the current owner (or the next
                # claimant of the still-PENDING event) propagates it.
                db.rollback()
                return
            self._defer(event, limits, note=reason)
            event.lease_owner = None
            event.lease_expires_at = None
            db.commit()


def _report_dict(report, *, remaining: int) -> dict:
    data = dataclasses.asdict(report)
    data["remaining_unerased"] = remaining
    return data
