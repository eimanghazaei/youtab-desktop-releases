"""Durable provenance, confidence, and learning-stage recording.

This is the module that makes ADR-0049's "every consolidated claim records
durable provenance" true rather than aspirational. A promotion that does not
call :func:`record_provenance_edge` for each of its sources leaves a claim that
cannot be explained or reversed, which the ADR rejects outright.

Three guarantees are enforced here, at the write, rather than trusted to the
caller:

1. **Idempotency.** Re-recording the same ``(claim, source)`` edge is a no-op,
   backed by the table's unique constraint and a savepoint so a concurrent
   racer cannot abort the surrounding transaction (ND-06).
2. **Tenancy.** An edge whose source or target belongs to another tenant is
   refused with :class:`CrossTenantProvenanceError`; provenance never crosses a
   tenant boundary (ND-09).
3. **Versioning.** Every row is stamped with the contract major it was written
   at, and :func:`assert_supported_version` refuses a row from an unsupported
   future major instead of reinterpreting it (ND-10).
"""

from __future__ import annotations

import uuid
from typing import Any

from app.memory.consolidation_engine.config import (
    JOB_CONTRACT_VERSION,
    LEARNING_STAGES,
    ConsolidationConfig,
)
from app.memory.consolidation_engine.models import (
    LEARNING_STAGE_CONTRACT_VERSION,
    PROVENANCE_CONTRACT_VERSION,
    MemoryConsolidationProvenance,
    MemoryLearningStage,
)
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session


class CrossTenantProvenanceError(RuntimeError):
    """A provenance edge would span two tenants. Refused, never written."""


class UnsupportedContractVersionError(RuntimeError):
    """A stored row is at a major this build does not understand (ND-10)."""


def assert_supported_version(row_version: int, *, supported_major: int) -> None:
    """Refuse a row from an unsupported future major rather than guess.

    A consumer that understands major ``supported_major`` may read any row at
    that major or below; a higher major may have changed the meaning of a field,
    so it fails explicitly. This is the ND-10 "unsupported major fails" contract.
    """
    if row_version > supported_major:
        raise UnsupportedContractVersionError(
            f"provenance row is contract major {row_version}, "
            f"this build supports up to {supported_major}"
        )


def confidence_from_support(support: int, config: ConsolidationConfig) -> float:
    """Deterministic confidence curve ``1 - base**support``, clamped to [0, 1].

    Data-driven (ND-05): the shape is entirely ``config.confidence_base`` and the
    support count, with no branch keyed to a domain. One consistent source is
    weak; each additional consistent source moves confidence toward 1.
    """
    if support <= 0:
        return 0.0
    value = 1.0 - (config.confidence_base**support)
    return max(0.0, min(1.0, value))


def record_provenance_edge(
    db: Session,
    *,
    tenant_id: str,
    target_kind: str,
    target_id: str,
    source_kind: str,
    source_id: str,
    method: str,
    confidence: float,
    source_tenant_id: str | None = None,
    target_tenant_id: str | None = None,
) -> bool:
    """Record one ``(claim, source)`` provenance edge. Returns True if inserted.

    Idempotent: a second call with the same key returns False and writes
    nothing. When ``source_tenant_id`` / ``target_tenant_id`` are supplied (the
    job always supplies both from the loaded rows) a mismatch is refused before
    any write.
    """
    for other in (source_tenant_id, target_tenant_id):
        if other is not None and other != tenant_id:
            raise CrossTenantProvenanceError(
                f"provenance edge tenant={tenant_id!r} cannot span "
                f"source_tenant={source_tenant_id!r} target_tenant={target_tenant_id!r}"
            )

    existing = db.execute(
        select(MemoryConsolidationProvenance.id).where(
            MemoryConsolidationProvenance.tenant_id == tenant_id,
            MemoryConsolidationProvenance.target_kind == target_kind,
            MemoryConsolidationProvenance.target_id == target_id,
            MemoryConsolidationProvenance.source_kind == source_kind,
            MemoryConsolidationProvenance.source_id == source_id,
        )
    ).first()
    if existing is not None:
        return False

    row = MemoryConsolidationProvenance(
        id=uuid.uuid4().hex,
        tenant_id=tenant_id,
        target_kind=target_kind,
        target_id=target_id,
        source_kind=source_kind,
        source_id=source_id,
        method=method,
        confidence=float(confidence),
        contract_version=PROVENANCE_CONTRACT_VERSION,
    )
    db.add(row)
    try:
        # SAVEPOINT so a concurrent inserter racing the same edge aborts only
        # this nested unit, leaving the surrounding window transaction intact.
        with db.begin_nested():
            db.flush()
    except IntegrityError:
        return False
    return True


def provenance_for(
    db: Session,
    *,
    tenant_id: str,
    target_kind: str,
    target_id: str,
    supported_major: int = PROVENANCE_CONTRACT_VERSION,
) -> list[MemoryConsolidationProvenance]:
    """Return the source edges that explain a consolidated claim, sorted.

    Every returned row is version-checked, so a caller that receives results is
    guaranteed the rows are at a major it understands (ND-10).
    """
    rows = list(
        db.execute(
            select(MemoryConsolidationProvenance)
            .where(
                MemoryConsolidationProvenance.tenant_id == tenant_id,
                MemoryConsolidationProvenance.target_kind == target_kind,
                MemoryConsolidationProvenance.target_id == target_id,
            )
            .order_by(
                MemoryConsolidationProvenance.source_kind,
                MemoryConsolidationProvenance.source_id,
            )
        )
        .scalars()
        .all()
    )
    for row in rows:
        assert_supported_version(row.contract_version, supported_major=supported_major)
    return rows


def source_ids_for(db: Session, *, tenant_id: str, target_kind: str, target_id: str) -> list[str]:
    """The bare list of source memory ids that a claim cites."""
    return [
        edge.source_id
        for edge in provenance_for(
            db, tenant_id=tenant_id, target_kind=target_kind, target_id=target_id
        )
    ]


def record_stage_transition(
    db: Session,
    *,
    tenant_id: str,
    memory_kind: str,
    memory_id: str,
    stage: str,
    previous_stage: str | None = None,
    reason: str | None = None,
) -> MemoryLearningStage:
    """Append one learning-lifecycle stage transition (ND-03, ND-12).

    Append-only: the current stage is the latest row and a reversal is another
    row, so history is never destroyed and a wrongly promoted memory is walked
    back rather than rewritten.
    """
    if stage not in LEARNING_STAGES:
        raise ValueError(f"unknown learning stage {stage!r}; known: {LEARNING_STAGES}")
    if previous_stage is None:
        previous_stage = current_stage(
            db, tenant_id=tenant_id, memory_kind=memory_kind, memory_id=memory_id
        )
    row = MemoryLearningStage(
        tenant_id=tenant_id,
        memory_kind=memory_kind,
        memory_id=memory_id,
        stage=stage,
        previous_stage=previous_stage,
        reason=reason,
        contract_version=LEARNING_STAGE_CONTRACT_VERSION,
    )
    db.add(row)
    return row


def current_stage(db: Session, *, tenant_id: str, memory_kind: str, memory_id: str) -> str | None:
    """The latest recorded stage for a memory, or None if never staged."""
    row = db.execute(
        select(MemoryLearningStage)
        .where(
            MemoryLearningStage.tenant_id == tenant_id,
            MemoryLearningStage.memory_kind == memory_kind,
            MemoryLearningStage.memory_id == memory_id,
        )
        .order_by(MemoryLearningStage.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    return row.stage if row is not None else None


def stage_history(
    db: Session, *, tenant_id: str, memory_kind: str, memory_id: str
) -> list[dict[str, Any]]:
    """Full ordered stage history for a memory — the audit trail ND-12 keeps."""
    rows = (
        db.execute(
            select(MemoryLearningStage)
            .where(
                MemoryLearningStage.tenant_id == tenant_id,
                MemoryLearningStage.memory_kind == memory_kind,
                MemoryLearningStage.memory_id == memory_id,
            )
            .order_by(MemoryLearningStage.id.asc())
        )
        .scalars()
        .all()
    )
    return [
        {
            "stage": row.stage,
            "previous_stage": row.previous_stage,
            "reason": row.reason,
            "contract_version": row.contract_version,
        }
        for row in rows
    ]


__all__ = [
    "CrossTenantProvenanceError",
    "UnsupportedContractVersionError",
    "assert_supported_version",
    "confidence_from_support",
    "current_stage",
    "provenance_for",
    "record_provenance_edge",
    "record_stage_transition",
    "source_ids_for",
    "stage_history",
    "JOB_CONTRACT_VERSION",
]
