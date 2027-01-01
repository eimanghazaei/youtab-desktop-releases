"""The one seam ADR-0068 adds to the canonical source-memory write.

``MemoryStore.insert_episodic`` calls :func:`enqueue_extraction_if_eligible`
inside its existing transaction, just before ``db.commit()``. When eligible it
inserts one ``MemoryClaimExtractionJob`` (state QUEUED) so the source Memory and
its extraction job commit **atomically** — but it never runs an Engine,
embedding, or any unbounded work in that transaction, and it can never abort the
canonical write:

* with the feature flag OFF (the default) it returns immediately, so the write
  path is byte-for-byte the pre-ADR-0068 write;
* a duplicate enqueue (idempotency-key conflict) is swallowed in a SAVEPOINT so
  the memory write still commits;
* backpressure (too many in-flight jobs for the tenant) skips the enqueue rather
  than rejecting the authorized Memory write.

No generative call happens here. The job is durable optional work the async
worker picks up later.
"""

from __future__ import annotations

import logging

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import config
from .eligibility import evaluate_eligibility
from .enums import ErrorClass, JobState
from .fingerprint import job_idempotency_key, source_content_hash
from .models import MemoryClaimErasureEvent, MemoryClaimExtractionJob
from .scope import ClaimScope

logger = logging.getLogger(__name__)

#: In-flight states that count against per-tenant backpressure. ``DEFERRED`` is
#: deliberately excluded: a deferred job is durable work *waiting for capacity*,
#: not work consuming it, so deferred rows never block new enqueues.
_INFLIGHT = (JobState.QUEUED.value, JobState.RUNNING.value, JobState.RETRYABLE_FAILED.value)


def _build_extraction_job(**columns) -> MemoryClaimExtractionJob:
    """Construct one extraction-job row. A single seam so the row is built in one
    place (and so a fault-injection test can simulate a transient insert failure
    without touching the query that references the same model class)."""

    return MemoryClaimExtractionJob(**columns)


def enqueue_extraction_if_eligible(
    db: Session,
    *,
    scope: ClaimScope,
    source_memory_id: str,
    source_kind: str,
    source_origin: str,
    content: str | None,
) -> str | None:
    """Ensure an *eligible* source ends in one durable, queryable extraction outcome.

    Runs inside the caller's source-write transaction; never commits and never
    runs an Engine or embedding here. It preserves ordinary Memory availability —
    an ineligible source is a deterministic no-op — but it does NOT swallow an
    enqueue failure for an *eligible* source into a bare log line. ADR-0068's
    atomic source/job/audit contract requires every eligible source to reach
    exactly one of these durable outcomes, committed in the SAME transaction as
    the source:

    * a ``QUEUED`` extraction job (the normal path), OR
    * a ``DEFERRED`` job — a durable, queryable repair intent the enqueue
      reconciler (:mod:`app.memory_claims.reconcile`) promotes to ``QUEUED`` when
      capacity returns (per-tenant backpressure) or after a transient enqueue
      fault, OR
    * the transaction fails (this function raises) because not even the durable
      repair intent could be written — an eligible source is never committed with
      no job.

    Idempotent throughout: a duplicate (same source + same generations) is a
    no-op, so a retry, a replay, or two concurrent writers converge on exactly one
    job. Returns the job id, or ``None`` when extraction is disabled, the source is
    ineligible, or a job already existed.
    """

    if not config.extraction_enabled():
        return None

    import time

    from . import metrics

    limits = config.limits()
    policy_generation = config.eligibility_policy_generation()

    # 1. Deterministic eligibility gate. Pure (no DB): a total function of
    #    (source_kind, source_origin, content, policy_generation), so an
    #    *ineligible* source is durably and reproducibly skipped without a row —
    #    re-evaluating later gives the same answer. A bug in this pure gate cannot
    #    be "recovered" into a durable job, so it fails closed (raises) rather than
    #    silently dropping an authorized source.
    _t0 = time.perf_counter()
    try:
        decision = evaluate_eligibility(
            source_kind=source_kind,
            source_origin=source_origin,
            content=content,
            limits=limits,
            policy_generation=policy_generation,
        )
    except Exception:
        logger.exception(
            "memory_claims: eligibility gate raised; aborting the source write to "
            "avoid committing an unclassifiable source with no durable outcome"
        )
        raise
    metrics.observe_gate_seconds(time.perf_counter() - _t0)
    metrics.count_eligibility(decision.reason)
    if not decision.eligible:
        return None

    # 2. Eligible from here — the source MUST end in one durable outcome.
    source_hash = source_content_hash(content)
    purpose = config.extraction_purpose_name()
    schema_generation = config.schema_generation()
    idem = job_idempotency_key(
        scope,
        source_memory_id=source_memory_id,
        source_content_hash_value=source_hash,
        purpose=purpose,
        eligibility_policy_generation=policy_generation,
        schema_generation=schema_generation,
    )

    def _new_job(
        state: JobState, *, error_class: ErrorClass, last_error: str | None
    ) -> MemoryClaimExtractionJob:
        return _build_extraction_job(
            **scope.as_row_columns(),
            source_memory_id=source_memory_id,
            source_kind=source_kind,
            source_generation=1,
            source_content_hash=source_hash,
            purpose=purpose,
            eligibility_policy_generation=policy_generation,
            schema_generation=schema_generation,
            eligibility_reason=decision.reason,
            idempotency_key=idem,
            state=state.value,
            max_attempts=limits.max_attempts,
            error_class=error_class.value,
            last_error=last_error,
        )

    # 3. Per-tenant backpressure probe, inside a SAVEPOINT so a transient DB fault
    #    on the COUNT rolls back cleanly and leaves the enclosing source write
    #    intact — we still record a durable DEFERRED job below.
    defer_reason: str | None = None
    try:
        with db.begin_nested():
            inflight = db.scalar(
                select(func.count())
                .select_from(MemoryClaimExtractionJob)
                .where(
                    MemoryClaimExtractionJob.tenant_id == scope.tenant_id,
                    MemoryClaimExtractionJob.state.in_(_INFLIGHT),
                )
            )
        if inflight is not None and inflight >= limits.per_tenant_inflight:
            defer_reason = "backpressure"
    except Exception:  # noqa: BLE001 - defer to a durable record, don't drop the source
        logger.warning(
            "memory_claims: backpressure probe failed; deferring for durable recovery",
            exc_info=True,
        )
        defer_reason = "backpressure_probe_error"

    # 4. Normal path: try to enqueue a QUEUED job. A duplicate is the idempotent
    #    no-op (a durable job already exists). An UNEXPECTED fault does not abort
    #    the source write and is NOT swallowed — it falls through to a durable
    #    DEFERRED record.
    if defer_reason is None:
        try:
            with db.begin_nested():
                job = _new_job(JobState.QUEUED, error_class=ErrorClass.NONE, last_error=None)
                db.add(job)
                db.flush()
            return job.job_id
        except IntegrityError:
            logger.info("memory_claims: extraction job already enqueued (idempotent)")
            return None
        except Exception:  # noqa: BLE001 - record a durable repair intent, don't swallow
            logger.warning(
                "memory_claims: queued enqueue failed unexpectedly; recording a durable "
                "DEFERRED job for reconciliation",
                exc_info=True,
            )
            defer_reason = "enqueue_error"

    # 5. Deferred path: record a durable, queryable DEFERRED job. If EVEN this
    #    cannot be written, the durable state cannot be represented, so we abort
    #    the source write (raise) rather than commit an eligible source we cannot
    #    account for.
    metrics.count_eligibility(defer_reason)
    error_class = ErrorClass.NONE if defer_reason == "backpressure" else ErrorClass.TRANSIENT_DB
    try:
        with db.begin_nested():
            job = _new_job(JobState.DEFERRED, error_class=error_class, last_error=defer_reason)
            db.add(job)
            db.flush()
        return job.job_id
    except IntegrityError:
        logger.info("memory_claims: extraction job already present; no deferred record needed")
        return None
    except Exception:
        logger.error(
            "memory_claims: could not record a durable extraction outcome for an eligible "
            "source; aborting the source write so the caller retries",
            exc_info=True,
        )
        raise


def enqueue_source_erasure(
    db: Session,
    *,
    scope: ClaimScope,
    source_memory_id: str,
    reason: str | None = None,
) -> str | None:
    """Record a durable claim-erasure request for ``source_memory_id``.

    Runs inside the caller's source-forget transaction, so the erasure event and
    the canonical forget commit **atomically**: if the event cannot be recorded,
    the whole forget rolls back and the caller retries, so a forgotten source can
    never leave orphaned claims behind. It never runs an Engine and never mutates
    the claim authority tables — it inserts one scoped, idempotent *request* that
    a least-privilege maintenance worker propagates later
    (:mod:`app.memory_claims.erasure_worker`). The ordinary runtime role therefore
    needs only INSERT on this one event table (design companion, "Owner decision —
    erasure propagation"; ADR-0068 §5.9).

    Unlike :func:`enqueue_extraction_if_eligible`, a genuine failure here is NOT
    swallowed: erasure is a privacy guarantee, so an infrastructure error must
    abort the forget rather than silently drop the propagation request. Only a
    duplicate (the source was already requested for erasure in this scope) is a
    no-op, contained in a SAVEPOINT so the forget still commits.

    Returns the new erasure id, or ``None`` when the feature is disabled or the
    request already existed.
    """

    if not config.erasure_propagation_enabled():
        return None

    event = MemoryClaimErasureEvent(
        **scope.as_row_columns(),
        source_memory_id=source_memory_id,
        reason=reason,
    )
    try:
        with db.begin_nested():
            db.add(event)
            db.flush()
    except IntegrityError:
        # Already requested (uq_claim_erasure_source on tenant+source): the
        # durable event exists and will be propagated exactly once. Idempotent
        # no-op; the enclosing forget proceeds.
        logger.info("memory_claims: source erasure already requested (idempotent)")
        return None
    return event.erasure_id
