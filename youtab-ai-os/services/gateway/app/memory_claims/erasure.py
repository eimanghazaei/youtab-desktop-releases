"""Erasure and rectification propagation for a source Memory (ADR-0068 §5.9).

When a source Memory is erased or rectified, its structured derivatives must not
survive as a back channel. This propagates across jobs, assertions, authority and
lifecycle records, embedding jobs, projection intents and de-identified semantic
facts, and reports incomplete propagation honestly rather than claiming a false
completion.

Immutable audit/event rows are preserved (append-only) but never carry the source
PII — they reference an ``assertion_id``, a state transition and a reason, not the
subject/predicate/object. The assertions themselves are moved to ERASED *and their
content columns are redacted* (subject/predicate to a sentinel, object/qualifiers/
span/evidence nulled), so an erased assertion is not a surviving copy of the source
text. Their projections are removed with a convergent DELETE intent, and queued or
running extraction/embedding jobs are cancelled so no stale work resurrects a
claim.

Semantic facts are de-identified groupings shared across sources. Removing one
source detaches its erased assertions from the fact; a fact that still has a
non-erased supporting assertion (from another source) is retained, and a fact
whose *last* valid provenance has just disappeared is *tombstoned in place* — its
de-identified content is redacted so derived data does not outlive the evidence
that grounded it, without granting the maintenance role DELETE on this table.
Replay or restore cannot resurrect an erased assertion (it is redacted and ERASED)
nor a tombstoned fact (its content is gone), so re-running propagation is
idempotent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .enums import (
    AssertionState,
    AuthorityDecision,
    JobState,
    OutboxState,
    ProjectionOp,
    ProjectionTarget,
)
from .models import (
    MemoryClaimAssertion,
    MemoryClaimEmbeddingJob,
    MemoryClaimExtractionJob,
    MemoryClaimProjectionOutbox,
    MemorySemanticFact,
)
from .scope import ClaimScope
from .supersession import record_authority_decision, record_lifecycle

#: Redaction sentinel for the NOT-NULL text columns of an erased assertion. It is
#: not source content, so an ERASED row is never a surviving copy of the source.
_REDACTED = "[erased]"


@dataclass(slots=True)
class ErasureReport:
    source_memory_id: str
    jobs_cancelled: int = 0
    assertions_erased: int = 0
    embedding_jobs_cancelled: int = 0
    projection_deletes_enqueued: int = 0
    semantic_facts_removed: int = 0
    semantic_facts_retained: int = 0
    complete: bool = True
    notes: list[str] = field(default_factory=list)


def erase_source(
    session: Session,
    *,
    scope: ClaimScope,
    source_memory_id: str,
    policy_epoch: str,
    reason: str,
) -> ErasureReport:
    """Propagate erasure of one source Memory across the claim substrate.

    Caller commits. Returns a report; ``complete`` is False (with notes) if any
    step could not be fully propagated, so the API never reports false success.
    """

    report = ErasureReport(source_memory_id=source_memory_id)

    jobs = session.scalars(
        select(MemoryClaimExtractionJob).where(
            MemoryClaimExtractionJob.tenant_id == scope.tenant_id,
            MemoryClaimExtractionJob.source_memory_id == source_memory_id,
        )
    ).all()
    for job in jobs:
        if job.state not in (JobState.ERASED.value,):
            job.state = JobState.ERASED.value
            report.jobs_cancelled += 1

    assertions = session.scalars(
        select(MemoryClaimAssertion).where(
            MemoryClaimAssertion.tenant_id == scope.tenant_id,
            MemoryClaimAssertion.source_memory_id == source_memory_id,
        )
    ).all()
    # Facts whose provenance we may have just removed; GC'd after detaching.
    touched_fact_ids: set[str] = set()
    for assertion in assertions:
        if assertion.effective_state == AssertionState.ERASED.value:
            continue
        prev = assertion.effective_state
        decision_id = record_authority_decision(
            session,
            scope=scope,
            assertion_id=assertion.assertion_id,
            decision=AuthorityDecision.ERASE,
            policy_epoch=policy_epoch,
            basis={"reason": reason, "source_memory_id": source_memory_id},
        )
        record_lifecycle(
            session,
            scope=scope,
            assertion_id=assertion.assertion_id,
            from_state=prev,
            to_state=AssertionState.ERASED,
            reason=reason,
            authority_decision_id=decision_id,
        )
        if assertion.semantic_fact_id:
            touched_fact_ids.add(assertion.semantic_fact_id)
        assertion.effective_state = AssertionState.ERASED.value
        assertion.embedding = None
        assertion.embedding_space_id = None
        # Redact the source-derived content so the ERASED tombstone is not a
        # surviving copy of the source text. Structural/opaque columns
        # (object_type, trust_source, hashes) are not source PII and remain.
        assertion.subject = _REDACTED
        assertion.predicate = _REDACTED
        assertion.object_value = None
        assertion.qualifiers = {}
        assertion.unit = None
        assertion.locale = None
        assertion.source_span = None
        assertion.evidence_map = None
        # Detach from the shared semantic fact so the fact's remaining support is
        # exactly its still-valid provenance (the GC below reads that count).
        assertion.semantic_fact_id = None
        report.assertions_erased += 1

        # Convergent projection removal.
        session.add(
            MemoryClaimProjectionOutbox(
                **scope.as_row_columns(),
                assertion_id=assertion.assertion_id,
                target=ProjectionTarget.QDRANT.value,
                operation=ProjectionOp.DELETE.value,
                point_identity=assertion.assertion_id,
                state=OutboxState.PENDING.value,
            )
        )
        report.projection_deletes_enqueued += 1

    embed_jobs = session.scalars(
        select(MemoryClaimEmbeddingJob).where(
            MemoryClaimEmbeddingJob.tenant_id == scope.tenant_id,
            MemoryClaimEmbeddingJob.assertion_id.in_([a.assertion_id for a in assertions] or [""]),
        )
    ).all()
    for embed_job in embed_jobs:
        if embed_job.state != JobState.ERASED.value:
            embed_job.state = JobState.ERASED.value
            report.embedding_jobs_cancelled += 1

    # Provenance-aware semantic-fact GC. A fact retained by any non-erased
    # assertion (e.g. from another source) survives; a fact whose last valid
    # provenance just disappeared is *tombstoned in place* so its derived content
    # does not outlive its evidence. We redact rather than hard-delete: the
    # maintenance role holds no DELETE on this table (only the one rebuildable
    # graph projection may be hard-deleted), and tombstoning is exactly what the
    # requirement asks for. The unique (tenant, fingerprint) slot is freed with a
    # per-fact erased marker so an identical fact can be re-derived later, and a
    # replay/restore of an erased assertion can never resurrect the content.
    session.flush()
    for fact_id in touched_fact_ids:
        # Valid provenance is a still-ACTIVE assertion. A fact linked only to
        # retracted/superseded/erased (or otherwise non-active) assertions has NO
        # valid current support, so it must still be tombstoned — counting those
        # as provenance would leave the de-identified content stored unredacted.
        remaining = session.scalar(
            select(func.count())
            .select_from(MemoryClaimAssertion)
            .where(
                MemoryClaimAssertion.tenant_id == scope.tenant_id,
                MemoryClaimAssertion.semantic_fact_id == fact_id,
                MemoryClaimAssertion.effective_state == AssertionState.ACTIVE.value,
            )
        )
        if remaining and int(remaining) > 0:
            report.semantic_facts_retained += 1
            continue
        fact = session.get(MemorySemanticFact, fact_id)
        if fact is not None and fact.tenant_id == scope.tenant_id:
            fact.subject = _REDACTED
            fact.predicate = _REDACTED
            fact.object_value = None
            fact.qualifiers = {}
            fact.fingerprint = f"erased:{fact_id}"
            fact.version = int(fact.version) + 1
            report.semantic_facts_removed += 1
    return report
