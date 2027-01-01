"""The durable, leased, idempotent claim-extraction worker (ADR-0068 §5.4/5.5).

One accountable flow per job: claim under a lease, revalidate the source,
extract through the Simorgh router (untrusted), validate each candidate against
the source, then finalize **atomically** — assertions, semantic-fact links,
derivations, authority decisions, immutable supersession events, lifecycle
events, materialized effective state, projection-outbox and embedding intents,
and the terminal job state all commit together, or none do.

Crash-safety comes from the ordering: the lease is committed before the slow
provider call, the provider call holds no transaction, and finalization is a
single transaction whose last write is ``job_state = COMPLETED``. A crash before
that commit leaves the job leased; the lease expires and the job is reclaimed and
re-run. Re-running is idempotent: an assertion already current for its
(source, generation, fingerprint) is skipped, so replay never duplicates.

The extractor and source loader are injected so the whole flow is testable
deterministically without a live Engine or the memory store; the defaults use the
canonical router and the episodic memory table.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol

from sqlalchemy import and_, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import config, metrics
from ..authority import Candidate, decide_activation
from ..effective_state import apply_effective_state
from ..enums import (
    AssertionState,
    ErrorClass,
    JobState,
    OutboxState,
    ProjectionOp,
    ProjectionTarget,
    TrustSource,
)
from ..fingerprint import assertion_fingerprint, fact_fingerprint, slot_fingerprint
from ..models import (
    MemoryClaimAssertion,
    MemoryClaimDerivation,
    MemoryClaimEmbeddingJob,
    MemoryClaimExtractionJob,
    MemoryClaimProjectionOutbox,
    MemorySemanticFact,
)
from ..scope import ClaimScope
from ..supersession import apply_activation, record_lifecycle
from .contract import InvalidExtractionOutput, parse_candidates
from .router import Extractor, ExtractionResult, RouterExtractor
from .validation import validate_candidate

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class SourceRecord:
    exists: bool
    erased: bool
    content: str | None
    content_hash: str
    generation: int


class SourceLoader(Protocol):
    def load(
        self,
        session: Session,
        *,
        scope: ClaimScope,
        source_memory_id: str,
        lock: bool = False,
    ) -> SourceRecord: ...


class DefaultSourceLoader:
    """Reads the canonical episodic source row (lazy import of app.memory)."""

    def load(
        self,
        session: Session,
        *,
        scope: ClaimScope,
        source_memory_id: str,
        lock: bool = False,
    ) -> SourceRecord:
        from app.memory.models import MemoryEpisodic

        from ..fingerprint import source_content_hash

        # ND-09: tenant_id alone is not ownership — two users share one tenant.
        # The read is scoped to the job's full principal: same tenant AND
        # (tenant-shared MemoryEpisodic.user_id IS NULL, or the same user). The
        # worker runs as the maintenance role that can see rows across
        # principals, so this canonical owner-scoped query is the boundary.
        #
        # When ``lock`` is set (finalization), take a FOR SHARE lock on the source
        # row so a concurrent erasure/rectification (which UPDATEs the row) is
        # serialized with finalization: either it commits first and this read
        # sees the erased/changed state, or it waits until finalization commits.
        query = select(MemoryEpisodic).where(
            MemoryEpisodic.id == source_memory_id,
            MemoryEpisodic.tenant_id == scope.tenant_id,
            or_(
                MemoryEpisodic.user_id.is_(None),
                MemoryEpisodic.user_id == scope.user_id,
            ),
        )
        if lock and session.bind is not None and session.bind.dialect.name == "postgresql":
            query = query.with_for_update(read=True)
        row = session.scalars(query).first()
        if row is None:
            return SourceRecord(False, False, None, "", 1)
        lifecycle = getattr(row, "memory_lifecycle_state", "active")
        erased = (
            getattr(row, "content_erased_at", None) is not None
            or lifecycle not in (None, "active")
            or row.content is None
        )
        return SourceRecord(
            exists=True,
            erased=erased,
            content=row.content,
            content_hash=source_content_hash(row.content),
            generation=1,
        )


@dataclass(frozen=True, slots=True)
class ProcessOutcome:
    job_id: str
    state: str
    assertions_created: int
    reason: str


class ExtractionWorker:
    def __init__(
        self,
        session_factory,
        *,
        extractor: Extractor | None = None,
        source_loader: SourceLoader | None = None,
        worker_id: str | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._extractor = extractor or RouterExtractor()
        self._source_loader = source_loader or DefaultSourceLoader()
        self._worker_id = worker_id or f"claim-worker-{uuid.uuid4().hex[:8]}"

    # -- claim ---------------------------------------------------------------

    def claim_one(self) -> str | None:
        """Atomically claim one runnable job under a lease. Commits the lease."""

        limits = config.limits()
        now = _now()
        with self._session_factory() as db:
            query = (
                select(MemoryClaimExtractionJob)
                .where(
                    or_(
                        MemoryClaimExtractionJob.state == JobState.QUEUED.value,
                        and_(
                            MemoryClaimExtractionJob.state == JobState.RETRYABLE_FAILED.value,
                            or_(
                                MemoryClaimExtractionJob.next_retry_at.is_(None),
                                MemoryClaimExtractionJob.next_retry_at <= now,
                            ),
                        ),
                        and_(
                            MemoryClaimExtractionJob.state == JobState.RUNNING.value,
                            MemoryClaimExtractionJob.lease_expires_at.isnot(None),
                            MemoryClaimExtractionJob.lease_expires_at <= now,
                        ),
                    )
                )
                .order_by(MemoryClaimExtractionJob.created_at)
                .limit(1)
            )
            if db.bind.dialect.name == "postgresql":
                query = query.with_for_update(skip_locked=True)
            job = db.scalars(query).first()
            if job is None:
                return None
            created = job.created_at
            if created is not None:
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                metrics.observe_queue_lag_seconds((now - created).total_seconds())
            job.state = JobState.RUNNING.value
            job.lease_owner = self._worker_id
            job.lease_expires_at = now + timedelta(seconds=limits.lease_seconds)
            job.attempts = int(job.attempts) + 1
            job.updated_at = now
            db.commit()
            return job.job_id

    # -- process -------------------------------------------------------------

    def run_once(self) -> ProcessOutcome | None:
        job_id = self.claim_one()
        if job_id is None:
            return None
        return self.process_job(job_id)

    def process_job(self, job_id: str) -> ProcessOutcome:
        # Read the claimed job + source (own transaction; no lock held during the
        # provider call that follows).
        with self._session_factory() as db:
            job = db.get(MemoryClaimExtractionJob, job_id)
            if job is None:
                return ProcessOutcome(job_id, "missing", 0, "job_gone")
            scope = ClaimScope(
                tenant_id=job.tenant_id,
                user_id=job.user_id,
                workspace_id=job.workspace_id,
                agent_id=job.agent_id,
                memory_domain=job.memory_domain,
            )
            source = self._source_loader.load(
                db, scope=scope, source_memory_id=job.source_memory_id
            )
            source_content = source.content or ""
            source_hash_now = source.content_hash
            expected_hash = job.source_content_hash

        # Stale / erased source: terminal, no retry, no assertions.
        if not source.exists:
            return self._terminal(job_id, ErrorClass.STALE_SOURCE, "source_missing")
        if source.erased:
            return self._terminal(job_id, ErrorClass.ERASED_SOURCE, "source_erased")
        if source_hash_now != expected_hash:
            return self._terminal(job_id, ErrorClass.STALE_SOURCE, "source_changed")

        # Extraction (no DB transaction held). Fail-closed on an unconfigured
        # Engine: bounded retry, never a lost source memory.
        try:
            result = self._extractor.extract(source_content)
        except InvalidExtractionOutput:
            return self._terminal(job_id, ErrorClass.INVALID_OUTPUT, "invalid_output")
        except Exception as error:  # noqa: BLE001
            if _is_engine_not_executable(error):
                return self._retry(job_id, ErrorClass.PROVIDER_UNAVAILABLE, str(error))
            return self._retry(job_id, ErrorClass.PROVIDER_TIMEOUT, str(error))

        limits = config.limits()
        try:
            candidates = parse_candidates(
                result.raw_output, max_items=limits.max_assertions_per_source
            )
        except InvalidExtractionOutput as error:
            return self._terminal(job_id, ErrorClass.INVALID_OUTPUT, str(error))

        return self._finalize(job_id, scope, source_content, candidates, result)

    # -- finalization --------------------------------------------------------

    def _lock_job(self, db, job_id: str):
        """Fetch the extraction job under a FOR UPDATE row lock.

        The lock serializes finalization with lease reclamation and cancellation
        so two workers can never finalize the same job, and a write can never
        land after the lease was revoked. A no-op on SQLite (unit tests); the
        real guarantee is proven on PostgreSQL.
        """

        return db.get(MemoryClaimExtractionJob, job_id, with_for_update=True)

    def _lease_held(self, job, now: datetime) -> bool:
        """True only if this worker holds a RUNNING job on an UNEXPIRED lease.

        A lease that has passed ``lease_expires_at`` is eligible for reclamation,
        so a worker that ran past it must not finalize or terminally fail the job
        even before a replacement has committed the reclaim — it yields instead.
        Checked under the ``_lock_job`` FOR UPDATE lock, so it is atomic against a
        concurrent reclaim.
        """

        if job.state != JobState.RUNNING.value or job.lease_owner != self._worker_id:
            return False
        expires = job.lease_expires_at
        if expires is None:
            return False
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        return bool(expires > now)

    def _finalize(
        self,
        job_id: str,
        scope: ClaimScope,
        source_content: str,
        candidates,
        result: ExtractionResult,
    ) -> ProcessOutcome:
        limits = config.limits()
        policy_epoch = f"eligibility={config.eligibility_policy_generation()};schema={config.schema_generation()}"
        created = 0
        with self._session_factory() as db:
            # Lock the job row FOR UPDATE and prove this worker still owns a valid
            # lease on a RUNNING job. If the lease expired and another worker
            # reclaimed it (or it was cancelled/erased), the lease owner or state
            # no longer matches and this worker abandons finalization without
            # writing anything — no duplicate finalization, no write past a
            # revoked lease.
            job = self._lock_job(db, job_id)
            if job is None:
                return ProcessOutcome(job_id, "missing", 0, "job_gone")
            job_state = job.state
            source_memory_id = job.source_memory_id
            source_generation = job.source_generation
            expected_hash = job.source_content_hash
            if not self._lease_held(job, _now()):
                db.rollback()
                return ProcessOutcome(job_id, job_state, 0, "lease_lost_or_not_running")

            # Re-verify the source under a FOR SHARE lock inside the finalization
            # transaction: it may have been erased or rectified during the
            # (untransacted) provider call. The lock serializes this check with a
            # concurrent source erasure/modification, so a stale/erased/replaced
            # source can never be represented by claims that commit afterwards
            # (ADR-0068 §5.5).
            source = self._source_loader.load(
                db, scope=scope, source_memory_id=source_memory_id, lock=True
            )
            if not source.exists:
                db.rollback()
                return self._terminal(job_id, ErrorClass.STALE_SOURCE, "source_missing_at_finalize")
            if source.erased:
                db.rollback()
                return self._terminal(job_id, ErrorClass.ERASED_SOURCE, "source_erased_at_finalize")
            if source.content_hash != expected_hash or source.generation != source_generation:
                db.rollback()
                return self._terminal(job_id, ErrorClass.STALE_SOURCE, "source_changed_at_finalize")

            for candidate in candidates:
                verdict = validate_candidate(
                    candidate, source_content=source_content, limits=limits
                )
                if not verdict.valid:
                    logger.info("memory_claims: candidate rejected: %s", verdict.reason)
                    continue
                if self._persist_validated(db, scope, job, candidate, result, policy_epoch):
                    created += 1

            job.state = JobState.COMPLETED.value
            job.error_class = ErrorClass.NONE.value
            job.completed_at = _now()
            job.updated_at = _now()
            job.lease_owner = None
            job.lease_expires_at = None
            db.commit()
        metrics.count_job(JobState.COMPLETED.value)
        return ProcessOutcome(job_id, JobState.COMPLETED.value, created, "completed")

    def _persist_validated(
        self, db, scope, job, candidate, result: ExtractionResult, policy_epoch: str
    ) -> bool:
        fingerprint = assertion_fingerprint(
            scope,
            source_memory_id=job.source_memory_id,
            source_generation=job.source_generation,
            subject=candidate.subject,
            predicate=candidate.predicate,
            object_type=candidate.object_type,
            object_value=candidate.object_value,
            polarity=candidate.polarity,
            qualifiers=candidate.qualifiers,
            unit=candidate.unit,
            locale=candidate.locale,
        )
        # Idempotent replay: an assertion already current for this identity is
        # left alone (the DB partial-unique index is the race-safe backstop).
        existing = db.scalars(
            select(MemoryClaimAssertion).where(
                MemoryClaimAssertion.tenant_id == scope.tenant_id,
                MemoryClaimAssertion.source_memory_id == job.source_memory_id,
                MemoryClaimAssertion.source_generation == job.source_generation,
                MemoryClaimAssertion.fingerprint == fingerprint,
                MemoryClaimAssertion.system_valid_to.is_(None),
            )
        ).first()
        if existing is not None:
            return False

        fact = self._get_or_create_fact(db, scope, candidate)
        slot = slot_fingerprint(
            scope,
            subject=candidate.subject,
            predicate=candidate.predicate,
            qualifiers=candidate.qualifiers,
        )
        assertion = MemoryClaimAssertion(
            **scope.as_row_columns(),
            job_id=job.job_id,
            semantic_fact_id=fact.fact_id,
            source_memory_id=job.source_memory_id,
            source_generation=job.source_generation,
            source_content_hash=job.source_content_hash,
            fingerprint=fingerprint,
            slot_fingerprint=slot,
            subject=candidate.subject.strip(),
            predicate=candidate.predicate.strip(),
            object_type=candidate.object_type,
            object_value=candidate.object_value,
            polarity=candidate.polarity,
            qualifiers=candidate.qualifiers,
            unit=candidate.unit,
            locale=candidate.locale,
            source_span=candidate.source_span,
            trust_source=TrustSource.AI_INFERRED.value,
            confidence=candidate.confidence,
            valid_from=_iso(candidate.valid_from),
            observed_at=_iso(candidate.observed_at),
            asserted_at=_now(),
            effective_state=AssertionState.EXTRACTED.value,
        )
        try:
            with db.begin_nested():
                db.add(assertion)
                db.flush()
        except IntegrityError:
            # A concurrent worker won the race; converge to its row.
            return False

        record_lifecycle(
            db,
            scope=scope,
            assertion_id=assertion.assertion_id,
            from_state=None,
            to_state=AssertionState.EXTRACTED,
            reason="extracted",
        )
        db.add(
            MemoryClaimDerivation(
                **_derivation_scope(scope),
                assertion_id=assertion.assertion_id,
                job_id=job.job_id,
                source_span=candidate.source_span,
                extractor_impl_version="router-v1",
                extraction_schema_version=job.schema_generation,
                policy_epoch=policy_epoch,
                provider_id=result.provider_id,
                model_id=result.model_id,
                model_digest=result.model_digest,
                router_decision=result.router_decision,
                validation_evidence={"grounded": True},
                correlation_group=f"{job.source_memory_id}:{job.source_generation}",
            )
        )
        # Validated (not activated).
        assertion.effective_state = AssertionState.VALIDATED.value
        record_lifecycle(
            db,
            scope=scope,
            assertion_id=assertion.assertion_id,
            from_state=AssertionState.EXTRACTED.value,
            to_state=AssertionState.VALIDATED,
            reason="grounded_and_typed",
        )

        # Authority decision (activation / supersession / hold). Competition is
        # by conflict slot (subject+predicate+qualifiers), so a differing value
        # or polarity for the same slot is reconciled by trust and valid time.
        from ..supersession import current_active_for_slot

        current = current_active_for_slot(
            db,
            tenant_id=scope.tenant_id,
            slot_fingerprint=slot,
            exclude_assertion_id=assertion.assertion_id,
        )
        new_candidate = _as_candidate(assertion)
        assert new_candidate is not None  # a freshly-persisted assertion is never None
        outcome = decide_activation(new_candidate, _as_candidate(current))
        apply_activation(
            db, scope=scope, assertion=assertion, outcome=outcome, policy_epoch=policy_epoch
        )
        metrics.count_assertion(outcome.action)
        if outcome.supersede_target_id is not None:
            metrics.count_assertion("supersede")

        # Projection + embedding intents for a now-ACTIVE assertion.
        db.flush()
        if assertion.effective_state == AssertionState.ACTIVE.value:
            self._enqueue_projection(db, scope, assertion.assertion_id, ProjectionOp.UPSERT)
            self._enqueue_embedding(db, scope, assertion.assertion_id, job)
        if outcome.supersede_target_id is not None:
            # The superseded assertion must leave the projections.
            self._enqueue_projection(db, scope, outcome.supersede_target_id, ProjectionOp.DELETE)
        return True

    def _get_or_create_fact(self, db, scope, candidate) -> MemorySemanticFact:
        fp = fact_fingerprint(
            scope,
            subject=candidate.subject,
            predicate=candidate.predicate,
            object_type=candidate.object_type,
            object_value=candidate.object_value,
            polarity=candidate.polarity,
            qualifiers=candidate.qualifiers,
        )
        existing = db.scalars(
            select(MemorySemanticFact).where(
                MemorySemanticFact.tenant_id == scope.tenant_id,
                MemorySemanticFact.fingerprint == fp,
            )
        ).first()
        if existing is not None:
            return existing
        fact = MemorySemanticFact(
            **scope.as_row_columns(),
            fingerprint=fp,
            subject=candidate.subject.strip(),
            predicate=candidate.predicate.strip(),
            object_type=candidate.object_type,
            object_value=candidate.object_value,
            polarity=candidate.polarity,
            qualifiers=candidate.qualifiers,
        )
        try:
            with db.begin_nested():
                db.add(fact)
                db.flush()
        except IntegrityError:
            return db.scalars(
                select(MemorySemanticFact).where(
                    MemorySemanticFact.tenant_id == scope.tenant_id,
                    MemorySemanticFact.fingerprint == fp,
                )
            ).one()
        return fact

    def _enqueue_projection(self, db, scope, assertion_id: str, op: ProjectionOp) -> None:
        db.add(
            MemoryClaimProjectionOutbox(
                **_derivation_scope(scope),
                assertion_id=assertion_id,
                target=ProjectionTarget.QDRANT.value,
                operation=op.value,
                point_identity=assertion_id,
                state=OutboxState.PENDING.value,
            )
        )

    def _enqueue_embedding(self, db, scope, assertion_id: str, job) -> None:
        db.add(
            MemoryClaimEmbeddingJob(
                **_derivation_scope(scope),
                assertion_id=assertion_id,
                source_content_hash=job.source_content_hash,
                source_generation=job.source_generation,
                state=JobState.QUEUED.value,
            )
        )

    # -- terminal / retry ----------------------------------------------------

    def _terminal(self, job_id: str, error_class: ErrorClass, reason: str) -> ProcessOutcome:
        # Only the holder of a RUNNING job on an UNEXPIRED lease may fail it
        # terminally. Callers reach here after rolling back the finalize lock, so
        # the lease could have expired and another worker reclaimed the job; an
        # unconditional write would strand that worker's valid work, and a write on
        # an already-expired lease would race a reclaim. Re-lock FOR UPDATE and
        # re-prove the lease so the check and the write are atomic against reclaim.
        with self._session_factory() as db:
            job = self._lock_job(db, job_id)
            if job is None or not self._lease_held(job, _now()):
                db.rollback()
                return ProcessOutcome(
                    job_id, "lease_lost_or_not_running", 0, "lease_lost_before_terminal"
                )
            job.state = JobState.TERMINAL_FAILED.value
            job.error_class = error_class.value
            job.last_error = reason
            job.completed_at = _now()
            job.updated_at = _now()
            job.lease_owner = None
            job.lease_expires_at = None
            db.commit()
        metrics.count_job(JobState.TERMINAL_FAILED.value)
        return ProcessOutcome(job_id, JobState.TERMINAL_FAILED.value, 0, reason)

    def _retry(self, job_id: str, error_class: ErrorClass, reason: str) -> ProcessOutcome:
        # Same lease discipline as _finalize/_terminal: only the holder of a
        # RUNNING job on an UNEXPIRED lease may reschedule or terminally fail it.
        # Re-lock FOR UPDATE and re-prove the lease so an expired worker cannot
        # clobber a job another worker has reclaimed and strand its valid work.
        with self._session_factory() as db:
            job = self._lock_job(db, job_id)
            if job is None:
                return ProcessOutcome(job_id, "missing", 0, "job_gone")
            if not self._lease_held(job, _now()):
                db.rollback()
                return ProcessOutcome(
                    job_id, "lease_lost_or_not_running", 0, "lease_lost_before_retry"
                )
            if int(job.attempts) >= int(job.max_attempts):
                job.state = JobState.TERMINAL_FAILED.value
                job.error_class = error_class.value
                job.last_error = f"max_attempts: {reason}"
                job.completed_at = _now()
                state = JobState.TERMINAL_FAILED.value
            else:
                job.state = JobState.RETRYABLE_FAILED.value
                job.error_class = error_class.value
                job.last_error = reason
                backoff = min(600, 5 * (2 ** int(job.attempts)))
                job.next_retry_at = _now() + timedelta(seconds=backoff)
                state = JobState.RETRYABLE_FAILED.value
            job.lease_owner = None
            job.lease_expires_at = None
            job.updated_at = _now()
            db.commit()
        metrics.count_job(state)
        return ProcessOutcome(job_id, state, 0, reason)


def _derivation_scope(scope: ClaimScope) -> dict:
    """Scope columns for the child tables (all carry the full scope now)."""

    return scope.as_row_columns()


def _iso(value: str | None):
    if not value:
        return None
    try:
        from datetime import datetime as _dt

        return _dt.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def _as_candidate(assertion: MemoryClaimAssertion | None) -> Candidate | None:
    if assertion is None:
        return None
    return Candidate(
        assertion_id=assertion.assertion_id,
        fingerprint=assertion.fingerprint,
        trust_source=assertion.trust_source,
        polarity=assertion.polarity,
        object_value=assertion.object_value,
        valid_from=assertion.valid_from,
        confidence=assertion.confidence,
    )


def _is_engine_not_executable(error: Exception) -> bool:
    """True when the error is the fail-closed 'no Engine admitted' signal.

    Matched by class name to avoid importing the router (and its heavy graph) at
    module load; the class is app.brain.errors.EngineNotExecutable and its
    subclasses (e.g. ProviderConfigurationError).
    """

    for klass in type(error).__mro__:
        if klass.__name__ in {"EngineNotExecutable", "ProviderConfigurationError"}:
            return True
    return False
