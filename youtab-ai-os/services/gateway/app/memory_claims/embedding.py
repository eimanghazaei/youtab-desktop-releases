"""Deferred embedding for ACTIVE assertions (ADR-0068 §5.7/2.21).

Embedding is durable, leased, deferred work. Canonical claim state persists and
is recallable with the embedding absent; this worker fills the vector later, and
its failure never rejects or loses a claim. The PostgreSQL update to the
assertion and the terminal job state commit together; delivery to Qdrant is a
separate, idempotent projection step (:mod:`app.memory_claims.projection`) keyed
on a deterministic point identity.

The embedder is injected so the flow is testable without a model; the default
reuses the canonical memory embedding provider. When the provider is unavailable
the job is retried under bounded attempts — the claim is untouched.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Protocol

from sqlalchemy import and_, or_, select, update

from . import config
from .enums import AssertionState, ErrorClass, JobState
from .models import MemoryClaimAssertion, MemoryClaimEmbeddingJob

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Embedder(Protocol):
    def embed(self, text: str) -> tuple[list[float], str]:
        """Return (vector, embedding_space_id) for one text."""


class NonSemanticEmbeddingError(RuntimeError):
    """A semantic embedding provider is required but the resolved one is hash-only.

    Raised (fail closed) when
    :func:`app.memory_claims.config.require_semantic_embedding` is on and the
    process-wide active embedding engine is non-semantic. A claim embedded with a
    hash vector is retrievally worthless — recall becomes effectively random — so
    the claim workers refuse to embed rather than silently poison the projection
    (production-evidence blocker 3). This is a fail-visible terminal condition, not
    a graceful degradation.
    """


def resolve_claims_engine():
    """Return the canonical active embedding engine, fail-closed on a hash provider.

    Resolves the same ADR-0052 process-wide active engine as the canonical Memory
    write path (:func:`app.memory.embedding.registry.active_engine`), so a claim
    vector lands in exactly the canonical embedding *space* (coexistence, never a
    private ``"default"`` space) and carries a real, comparable
    ``embedding_space_id``. When a semantic provider is required and the active
    engine is non-semantic, raises :class:`NonSemanticEmbeddingError` instead of
    embedding with a hash vector. The descriptor also carries the provider, model,
    dimension and space id used to record embedding-space provenance in evidence.
    """

    from app.memory.embedding.registry import active_engine

    engine = active_engine()
    descriptor = engine.descriptor
    if config.require_semantic_embedding() and not descriptor.is_semantic:
        raise NonSemanticEmbeddingError(
            "MEMORY_CLAIMS requires a semantic embedding provider but the active "
            f"embedding engine is non-semantic (provider={descriptor.provider!r}, "
            f"space_id={descriptor.space_id}). Refusing to embed a claim with a hash "
            "vector. Configure MEMORY_EMBEDDING_PROVIDER to a semantic provider (e.g. "
            "fastembed) and make its model/cache available to this worker."
        )
    return engine


class DefaultEmbedder:
    """Embeds via the canonical ADR-0052 active engine (lazy, fail-closed).

    Returns ``(vector, embedding_space_id)`` where the space id is the *canonical*
    space id, so a claim vector is commensurable with canonical Memory vectors and
    never lands in an ad-hoc ``"default"`` space. Fail-closed on a non-semantic
    provider when the feature requires semantic embeddings (blocker 3).
    """

    def embed(self, text: str) -> tuple[list[float], str]:
        engine = resolve_claims_engine()
        vector = engine.embed([text])[0]
        return list(vector), engine.descriptor.space_id


class ClaimEmbeddingWorker:
    def __init__(
        self, session_factory, *, embedder: Embedder | None = None, worker_id: str | None = None
    ):
        self._session_factory = session_factory
        self._embedder = embedder or DefaultEmbedder()
        self._worker_id = worker_id or f"claim-embed-{uuid.uuid4().hex[:8]}"

    def claim_one(self) -> str | None:
        limits = config.limits()
        now = _now()
        with self._session_factory() as db:
            query = (
                select(MemoryClaimEmbeddingJob)
                .where(
                    or_(
                        MemoryClaimEmbeddingJob.state == JobState.QUEUED.value,
                        and_(
                            MemoryClaimEmbeddingJob.state == JobState.RETRYABLE_FAILED.value,
                            or_(
                                MemoryClaimEmbeddingJob.next_retry_at.is_(None),
                                MemoryClaimEmbeddingJob.next_retry_at <= now,
                            ),
                        ),
                        # Crash reclaim: a worker that died after committing the
                        # RUNNING lease leaves the job RUNNING with an expired
                        # lease. Without this branch the assertion would stay
                        # permanently un-embedded with no retry (mirrors the
                        # extraction worker's claim query).
                        and_(
                            MemoryClaimEmbeddingJob.state == JobState.RUNNING.value,
                            MemoryClaimEmbeddingJob.lease_expires_at.isnot(None),
                            MemoryClaimEmbeddingJob.lease_expires_at <= now,
                        ),
                    )
                )
                .order_by(MemoryClaimEmbeddingJob.created_at)
                .limit(1)
            )
            if db.bind.dialect.name == "postgresql":
                query = query.with_for_update(skip_locked=True)
            job = db.scalars(query).first()
            if job is None:
                return None
            job.state = JobState.RUNNING.value
            job.lease_owner = self._worker_id
            job.lease_expires_at = now + timedelta(seconds=limits.lease_seconds)
            job.attempts = int(job.attempts) + 1
            job.updated_at = now
            db.commit()
            return job.embed_job_id

    def _lock_job(self, db, job_id):
        """Fetch the embedding job under a FOR UPDATE row lock (PostgreSQL).

        The lock serializes finalization with lease reclamation, so a worker whose
        lease expired cannot interleave its assertion/vector write between the
        reclaiming worker's lease check and commit. A no-op on SQLite (unit tests);
        the real guarantee is proven on PostgreSQL.
        """

        lock = db.bind is not None and db.bind.dialect.name == "postgresql"
        return db.get(MemoryClaimEmbeddingJob, job_id, with_for_update=lock)

    def _lease_held(self, job, now: datetime) -> bool:
        """True only if THIS worker holds a RUNNING job on an UNEXPIRED lease.

        A lease past ``lease_expires_at`` is eligible for reclamation, so a worker
        that ran past it must write NOTHING — no vector, no completion — even before
        a replacement commits the reclaim. Checked under the ``_lock_job`` FOR UPDATE
        lock, so it is atomic against a concurrent reclaim.
        """

        if job.state != JobState.RUNNING.value or job.lease_owner != self._worker_id:
            return False
        expires = job.lease_expires_at
        if expires is None:
            return False
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        return bool(expires > now)

    def _complete_running_job(self, db, *, job_id, values) -> int:
        """Transition a job ONLY while THIS worker still holds an unexpired lease.

        Two guards, both required (Greptile P1 — reclaimed jobs must not accept a
        stale completion):

        * ``state = 'running'`` — erasure sets a job to ERASED in a separate
          transaction, so an erased job can never be marked completed, retryable or
          rescheduled again;
        * ``lease_owner = me AND lease_expires_at > now`` — if this worker's provider
          call overran its lease and another worker reclaimed the (still RUNNING)
          job, the reclaiming worker owns the lease now, so this worker's late write
          matches nothing (rowcount 0): it can neither install a stale embedding nor
          clear the replacement's lease nor finalize the replacement's job.

        Returns the affected-row count.
        """

        now = _now()
        return db.execute(
            update(MemoryClaimEmbeddingJob)
            .where(
                MemoryClaimEmbeddingJob.embed_job_id == job_id,
                MemoryClaimEmbeddingJob.state == JobState.RUNNING.value,
                MemoryClaimEmbeddingJob.lease_owner == self._worker_id,
                MemoryClaimEmbeddingJob.lease_expires_at > now,
            )
            .values(lease_owner=None, lease_expires_at=None, updated_at=now, **values)
            # The lease comparison is resolved in SQL; skip the ORM's in-Python
            # WHERE evaluator, which cannot compare a SQLite-naive stored datetime
            # against a tz-aware ``now`` (real PostgreSQL compares them in SQL).
            .execution_options(synchronize_session=False)
        ).rowcount

    def process_one(self) -> str | None:
        job_id = self.claim_one()
        if job_id is None:
            return None
        # Read the assertion text (own tx). Extract plain values; no ORM instance
        # is read after this block closes.
        with self._session_factory() as db:
            job = db.get(MemoryClaimEmbeddingJob, job_id)
            if job is None:
                return None
            tenant_id = job.tenant_id
            assertion_id = job.assertion_id
            assertion = db.get(MemoryClaimAssertion, assertion_id)
            if assertion is None or assertion.tenant_id != tenant_id:
                # Source assertion gone (e.g. erased) -> complete as a no-op, but
                # only while the job is still RUNNING (never touch an ERASED job).
                self._complete_running_job(
                    db,
                    job_id=job_id,
                    values={
                        "state": JobState.COMPLETED.value,
                        "error_class": ErrorClass.NONE.value,
                        "last_error": "assertion_missing_at_embed",
                    },
                )
                db.commit()
                return job_id
            text = f"{assertion.subject} {assertion.predicate} {assertion.object_value}"

        try:
            vector, space = self._embedder.embed(text)
        except Exception as error:  # noqa: BLE001 - provider outage must not lose the claim
            return self._retry(job_id, str(error))

        # Finalize under the job's FOR UPDATE lock, AFTER proving this worker still
        # holds an unexpired lease (Greptile P1 — a stale worker must not overwrite a
        # reclaimed embedding). If the lease expired and another worker reclaimed the
        # job, this worker writes NOTHING: no assertion/vector update, no completion.
        # Holding the lock also serializes against the reclaimer, so the vector write
        # and the job completion are one atomic, lease-guarded step. The
        # ACTIVE/system_valid_to guard still makes erasure/supersession win over a
        # late — but legitimately leased — write.
        with self._session_factory() as db:
            now = _now()
            # A distinct name from the read-phase ``job`` above: the whole lifecycle
            # of this instance is inside THIS block (locked, mutated, committed), so
            # it never outlives its session.
            leased = self._lock_job(db, job_id)
            if leased is None:
                return job_id
            if not self._lease_held(leased, now):
                db.rollback()
                return job_id
            wrote = db.execute(
                update(MemoryClaimAssertion)
                .where(
                    MemoryClaimAssertion.assertion_id == assertion_id,
                    MemoryClaimAssertion.tenant_id == tenant_id,
                    MemoryClaimAssertion.effective_state == AssertionState.ACTIVE.value,
                    MemoryClaimAssertion.system_valid_to.is_(None),
                )
                .values(embedding=vector, embedding_space_id=space, updated_at=now)
                .execution_options(synchronize_session=False)
            ).rowcount
            leased.state = JobState.COMPLETED.value
            leased.error_class = ErrorClass.NONE.value
            leased.lease_owner = None
            leased.lease_expires_at = None
            leased.updated_at = now
            if wrote:
                leased.embedding_space_id = space
            else:
                leased.last_error = "assertion_not_active_at_finalize"
            db.commit()
        return job_id

    def _retry(self, job_id: str, reason: str) -> str:
        with self._session_factory() as db:
            job = db.get(MemoryClaimEmbeddingJob, job_id)
            if job is None:
                return job_id
            attempts = int(job.attempts)
            max_attempts = int(job.max_attempts)
            values: dict = {
                "error_class": ErrorClass.PROVIDER_UNAVAILABLE.value,
                "last_error": reason,
            }
            if attempts >= max_attempts:
                values["state"] = JobState.TERMINAL_FAILED.value
            else:
                values["state"] = JobState.RETRYABLE_FAILED.value
                values["next_retry_at"] = _now() + timedelta(seconds=min(600, 5 * (2**attempts)))
            # Conditional: only reschedule a job that is still RUNNING; an ERASED
            # job (erasure won the race) must never be scheduled again.
            self._complete_running_job(db, job_id=job_id, values=values)
            db.commit()
        return job_id
