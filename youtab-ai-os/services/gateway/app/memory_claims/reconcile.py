"""Promote DEFERRED extraction jobs to QUEUED when capacity returns (ADR-0068).

The write hook (:func:`app.memory_claims.write_hook.enqueue_extraction_if_eligible`)
records a durable ``DEFERRED`` extraction job whenever an *eligible* source could
not be enqueued immediately — per-tenant backpressure, or a transient enqueue
fault. A ``DEFERRED`` job is a queryable repair intent: it is committed atomically
with the source, the extraction worker never claims it, and it does not count as
in-flight. This maintenance arm is the recovery path that turns those repair
intents back into real work.

It drains ``DEFERRED`` jobs oldest-first under ``FOR UPDATE SKIP LOCKED``,
re-checks per-tenant backpressure, and:

* promotes one to ``QUEUED`` (now claimable by the extraction worker) when there
  is room, so the eligible source is eventually extracted — exactly once, because
  the job already exists and carries the source's idempotency key; or
* leaves it ``DEFERRED`` with capped exponential backoff when the tenant is still
  at capacity, so it keeps trying until room appears and never starves.

Crash safety: the whole claim-decide-commit runs in one transaction holding the
row lock, so two reconcilers never promote the same job, and a crashed reconciler
simply releases its lock — the still-``DEFERRED`` job is reclaimed on the next
pass. Promotion is idempotent: re-running against an already-``QUEUED`` (or erased)
job is a no-op.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, or_, select

from . import config
from .enums import ErrorClass, JobState
from .models import MemoryClaimExtractionJob

logger = logging.getLogger(__name__)

#: In-flight states that count against per-tenant capacity (mirrors write_hook).
_INFLIGHT = (JobState.QUEUED.value, JobState.RUNNING.value, JobState.RETRYABLE_FAILED.value)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ClaimEnqueueReconciler:
    """Drains DEFERRED extraction jobs under the ordinary claim-worker role."""

    def __init__(self, session_factory, *, worker_id: str | None = None):
        self._session_factory = session_factory
        self._worker_id = worker_id or f"claim-reconcile-{uuid.uuid4().hex[:8]}"

    def reconcile_once(self) -> str | None:
        """Promote or re-defer one claimable DEFERRED job. Returns its id, or None."""

        limits = config.limits()
        now = _now()
        with self._session_factory() as db:
            query = (
                select(MemoryClaimExtractionJob)
                .where(
                    MemoryClaimExtractionJob.state == JobState.DEFERRED.value,
                    or_(
                        MemoryClaimExtractionJob.next_retry_at.is_(None),
                        MemoryClaimExtractionJob.next_retry_at <= now,
                    ),
                )
                .order_by(MemoryClaimExtractionJob.created_at)
                .limit(1)
            )
            if db.bind is not None and db.bind.dialect.name == "postgresql":
                query = query.with_for_update(skip_locked=True)
            job = db.scalars(query).first()
            if job is None:
                return None
            job_id = job.job_id

            inflight = db.scalar(
                select(func.count())
                .select_from(MemoryClaimExtractionJob)
                .where(
                    MemoryClaimExtractionJob.tenant_id == job.tenant_id,
                    MemoryClaimExtractionJob.state.in_(_INFLIGHT),
                )
            )
            if inflight is not None and inflight >= limits.per_tenant_inflight:
                # Still no room. Keep the durable repair intent, back off, and let a
                # later pass reclaim it. It is never dropped.
                job.attempts = int(job.attempts) + 1
                delay = min(600, 5 * (2 ** min(int(job.attempts), 12)))
                job.next_retry_at = now + timedelta(seconds=delay)
                db.commit()
                return job_id

            # Room: promote to QUEUED. The extraction worker now owns it; the source
            # is extracted exactly once (the job's idempotency key was fixed at
            # write time, so no second job can be created for the same source).
            job.state = JobState.QUEUED.value
            job.next_retry_at = None
            job.last_error = None
            job.error_class = ErrorClass.NONE.value
            db.commit()
            logger.info("memory_claims: promoted deferred extraction job %s to QUEUED", job_id)
            return job_id

    def drain(self, *, max_iterations: int = 1000) -> int:
        """Reconcile until no claimable DEFERRED job remains or the bound is hit.

        Returns the number of jobs promoted to QUEUED. A job that is re-deferred
        (still no capacity) is not counted as promoted and, because it is stamped
        with a future ``next_retry_at``, is not immediately re-selected — so the
        loop terminates instead of spinning on a capacity-bound tenant.
        """

        promoted = 0
        for _ in range(max_iterations):
            job_id = self.reconcile_once()
            if job_id is None:
                break
            # Did this pass promote (QUEUED) or re-defer (capacity-bound)?
            with self._session_factory() as db:
                job = db.get(MemoryClaimExtractionJob, job_id)
            if job is not None and job.state == JobState.QUEUED.value:
                promoted += 1
            elif job is not None and job.state == JobState.DEFERRED.value:
                # The tenant is still at capacity; nothing more this drain can do.
                break
        return promoted
