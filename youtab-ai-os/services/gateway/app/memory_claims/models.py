"""Canonical PostgreSQL schema for ADR-0068 structured Memory Claims.

Eleven additive, normalized, RLS-scoped tables implement the Owner-selected S-C
substrate (dedicated claim tables, 1:N from source Memory) with SUP-2 typed
immutable supersession events. The four distinct identities the ADR mandates are
kept separate — extraction job, assertion, semantic fact and derivation — plus
the authority-decision, lifecycle-event, supersession-event, projection-outbox
and embedding-job tables that make activation, effective state, projection and
deferred embedding durable and crash-safe, a durable erasure-event table (the
forget path's outbox), and a per-point projection-delivery cursor
(``memory_claim_projection_state``) that makes external Qdrant delivery
monotonic and stale-write-safe.

Design choices, and why:

* **String UUID primary keys**, matching ``app/memory/models.py``; ids are minted
  in application code so they are known before flush (the FK-parent-first idiom).
* **SQLAlchemy 2.0 typed ``Mapped[...]`` columns** (as in
  ``app/agents/goal_db_models.py``) so instance attributes carry real Python
  types under mypy, not the ``Column`` descriptor.
* **Enums as ``String`` + ``CheckConstraint``**, not native PostgreSQL enum types,
  so expand/contract migrations never need a type rewrite. The allowed set is
  derived from the :mod:`app.memory_claims.enums` classes, so the constraint can
  never drift from the code.
* **Composite ``(id, tenant_id)`` uniqueness on every parent** and **composite
  foreign keys that carry ``tenant_id``**, mirroring the memory-audit/outbox
  pattern, so a child can only ever reference a parent in its own tenant and a
  foreign-key check can never disclose the existence of another tenant's row.
* **Row-Level Security is declared only in the migration** (0117), not here.
* **``source_memory_id`` is a logical reference, not a DB foreign key**, so the
  claim substrate stays decoupled from the ``app/memory`` tables (ADR-0059) and
  erasure propagation is an explicit, auditable application flow.

The tuple :data:`CLAIM_TABLES` lists the tables in foreign-key dependency order;
migration 0117 creates them from exactly these definitions so the migration and
the ORM metadata can never disagree (the ``alembic check`` drift gate).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from app.db.database import Base
from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from .enums import (
    AssertionState,
    AuthorityDecision,
    ErrorClass,
    JobState,
    ObjectType,
    OutboxState,
    Polarity,
    ProjectionOp,
    ProjectionTarget,
    SupersessionEventType,
    TrustSource,
)


def _new_id() -> str:
    return str(uuid.uuid4())


def _enum_check(column: str, enum_cls: type[Enum], name: str) -> CheckConstraint:
    """A CHECK that pins a String column to one enum's values, built from the
    enum so the database constraint and the Python vocabulary are one list."""

    values = ", ".join(f"'{member.value}'" for member in enum_cls)
    return CheckConstraint(f"{column} IN ({values})", name=name)


class MemoryClaimExtractionJob(Base):
    """Durable unit of optional asynchronous extraction, bound to one source
    generation. A queued or failed job is never a claim."""

    __tablename__ = "memory_claim_extraction_jobs"

    job_id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    workspace_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    memory_domain: Mapped[str] = mapped_column(String, nullable=False, index=True)

    source_memory_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    source_kind: Mapped[str] = mapped_column(String, nullable=False)
    source_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("1")
    )
    source_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    purpose: Mapped[str] = mapped_column(String, nullable=False)
    eligibility_policy_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    schema_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    eligibility_reason: Mapped[str | None] = mapped_column(String, nullable=True)

    idempotency_key: Mapped[str] = mapped_column(String(64), nullable=False)

    state: Mapped[str] = mapped_column(String, nullable=False, server_default=JobState.QUEUED.value)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("5"))

    lease_owner: Mapped[str | None] = mapped_column(String, nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    next_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    error_class: Mapped[str] = mapped_column(
        String, nullable=False, server_default=ErrorClass.NONE.value
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    routing_decision: Mapped[Any | None] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint("job_id", "tenant_id", name="uq_claim_job_id_tenant"),
        UniqueConstraint("tenant_id", "idempotency_key", name="uq_claim_job_idempotency"),
        _enum_check("state", JobState, "ck_claim_job_state"),
        _enum_check("error_class", ErrorClass, "ck_claim_job_error_class"),
        CheckConstraint("attempts >= 0", name="ck_claim_job_attempts_nonneg"),
        CheckConstraint(
            "(lease_owner IS NULL) = (lease_expires_at IS NULL)",
            name="ck_claim_job_lease_pair",
        ),
        Index("ix_claim_job_claimable", "state", "next_retry_at"),
        Index("ix_claim_job_scope_source", "tenant_id", "source_memory_id"),
    )


class MemorySemanticFact(Base):
    """A versioned semantic identity grouping equivalent assertions without
    merging their provenance, trust or independence."""

    __tablename__ = "memory_semantic_facts"

    fact_id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    workspace_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    memory_domain: Mapped[str] = mapped_column(String, nullable=False, index=True)

    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    subject: Mapped[str] = mapped_column(String, nullable=False)
    predicate: Mapped[str] = mapped_column(String, nullable=False)
    object_type: Mapped[str] = mapped_column(String, nullable=False)
    object_value: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    polarity: Mapped[str] = mapped_column(
        String, nullable=False, server_default=Polarity.POSITIVE.value
    )
    qualifiers: Mapped[Any] = mapped_column(JSON, nullable=False, default=dict)
    version: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("fact_id", "tenant_id", name="uq_claim_fact_id_tenant"),
        UniqueConstraint("tenant_id", "fingerprint", name="uq_claim_fact_fingerprint"),
        _enum_check("object_type", ObjectType, "ck_claim_fact_object_type"),
        _enum_check("polarity", Polarity, "ck_claim_fact_polarity"),
        Index("ix_claim_fact_scope", "tenant_id", "memory_domain"),
    )


class MemoryClaimAssertion(Base):
    """A single source-grounded assertion, stored as an immutable version.

    Effective state is a materialized cache of the immutable event log (see
    :mod:`app.memory_claims.effective_state`); ``system_valid_to IS NULL`` marks
    the current version. Bitemporal columns keep real-world valid time distinct
    from when the row was written.
    """

    __tablename__ = "memory_claim_assertions"

    assertion_id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    workspace_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    memory_domain: Mapped[str] = mapped_column(String, nullable=False, index=True)

    job_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    semantic_fact_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)

    source_memory_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    source_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("1")
    )
    source_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    slot_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    subject: Mapped[str] = mapped_column(String, nullable=False)
    predicate: Mapped[str] = mapped_column(String, nullable=False)
    object_type: Mapped[str] = mapped_column(String, nullable=False)
    object_value: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    polarity: Mapped[str] = mapped_column(
        String, nullable=False, server_default=Polarity.POSITIVE.value
    )
    qualifiers: Mapped[Any] = mapped_column(JSON, nullable=False, default=dict)
    unit: Mapped[str | None] = mapped_column(String, nullable=True)
    locale: Mapped[str | None] = mapped_column(String, nullable=True)

    source_span: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    evidence_map: Mapped[Any | None] = mapped_column(JSON, nullable=True)

    trust_source: Mapped[str] = mapped_column(String, nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    observed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    asserted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    source_event_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    system_valid_from: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    system_valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    supersedes_version_of: Mapped[str | None] = mapped_column(String, nullable=True)

    effective_state: Mapped[str] = mapped_column(
        String, nullable=False, server_default=AssertionState.EXTRACTED.value
    )

    # ``none_as_null`` so a cleared vector renders as SQL NULL (not the JSON
    # literal 'null'); the CHECK "embedding IS NULL OR space IS NOT NULL" relies
    # on that, and erasure sets embedding=None to remove the vector.
    embedding: Mapped[Any | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    embedding_space_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("assertion_id", "tenant_id", name="uq_claim_assertion_id_tenant"),
        ForeignKeyConstraint(
            ["job_id", "tenant_id"],
            ["memory_claim_extraction_jobs.job_id", "memory_claim_extraction_jobs.tenant_id"],
            name="fk_claim_assertion_job_scope",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["semantic_fact_id", "tenant_id"],
            ["memory_semantic_facts.fact_id", "memory_semantic_facts.tenant_id"],
            name="fk_claim_assertion_fact_scope",
            ondelete="RESTRICT",
        ),
        _enum_check("object_type", ObjectType, "ck_claim_assertion_object_type"),
        _enum_check("polarity", Polarity, "ck_claim_assertion_polarity"),
        _enum_check("trust_source", TrustSource, "ck_claim_assertion_trust_source"),
        _enum_check("effective_state", AssertionState, "ck_claim_assertion_state"),
        CheckConstraint(
            "embedding IS NULL OR embedding_space_id IS NOT NULL",
            name="ck_claim_assertion_vector_has_space",
        ),
        # Lookup index for the write-path dedup query. The "one current version
        # per (source generation, fingerprint) per scope" uniqueness is a PARTIAL
        # unique index created as raw SQL in migration 0117 (kept out of ORM
        # metadata to avoid partial-index autogenerate drift / SQLite
        # over-constraint, as the repo already does for its functional GIN index).
        Index(
            "ix_claim_assertion_fingerprint",
            "tenant_id",
            "source_memory_id",
            "source_generation",
            "fingerprint",
        ),
        Index("ix_claim_assertion_recall", "tenant_id", "memory_domain", "effective_state"),
        Index("ix_claim_assertion_fact", "tenant_id", "semantic_fact_id"),
    )


class MemoryClaimAuthorityDecision(Base):
    """An immutable, append-only Simorgh authority decision over an assertion."""

    __tablename__ = "memory_claim_authority_decisions"

    decision_id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True)
    workspace_id: Mapped[str | None] = mapped_column(String, nullable=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True)
    memory_domain: Mapped[str] = mapped_column(String, nullable=False)

    assertion_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    decision: Mapped[str] = mapped_column(String, nullable=False)
    basis: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    trust_evaluation: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    policy_epoch: Mapped[str] = mapped_column(String, nullable=False)
    decided_by: Mapped[str] = mapped_column(String, nullable=False, server_default="simorgh")
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("decision_id", "tenant_id", name="uq_claim_decision_id_tenant"),
        ForeignKeyConstraint(
            ["assertion_id", "tenant_id"],
            ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
            name="fk_claim_decision_assertion_scope",
            ondelete="RESTRICT",
        ),
        _enum_check("decision", AuthorityDecision, "ck_claim_decision_verb"),
        Index("ix_claim_decision_assertion", "tenant_id", "assertion_id"),
    )


class MemoryClaimSupersessionEvent(Base):
    """A typed, immutable supersession event (ADR-0068 SUP-2)."""

    __tablename__ = "memory_claim_supersession_events"

    event_id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True)
    workspace_id: Mapped[str | None] = mapped_column(String, nullable=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True)
    memory_domain: Mapped[str] = mapped_column(String, nullable=False)

    event_type: Mapped[str] = mapped_column(String, nullable=False)
    superseded_assertion_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    superseding_assertion_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    reverses_event_id: Mapped[str | None] = mapped_column(String, nullable=True)
    authority_decision_id: Mapped[str] = mapped_column(String, nullable=False)

    valid_time_basis: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    trust_basis: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    evidence_strength: Mapped[Any | None] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("event_id", "tenant_id", name="uq_claim_event_id_tenant"),
        ForeignKeyConstraint(
            ["superseded_assertion_id", "tenant_id"],
            ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
            name="fk_claim_event_superseded_scope",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["superseding_assertion_id", "tenant_id"],
            ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
            name="fk_claim_event_superseding_scope",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["authority_decision_id", "tenant_id"],
            [
                "memory_claim_authority_decisions.decision_id",
                "memory_claim_authority_decisions.tenant_id",
            ],
            name="fk_claim_event_authority_scope",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["reverses_event_id", "tenant_id"],
            [
                "memory_claim_supersession_events.event_id",
                "memory_claim_supersession_events.tenant_id",
            ],
            name="fk_claim_event_reverses_scope",
            ondelete="RESTRICT",
        ),
        _enum_check("event_type", SupersessionEventType, "ck_claim_event_type"),
        CheckConstraint(
            "(event_type = 'retracts' AND superseding_assertion_id IS NULL) "
            "OR (event_type = 'supersedes' AND superseding_assertion_id IS NOT NULL) "
            "OR (event_type = 'reverses' AND reverses_event_id IS NOT NULL)",
            name="ck_claim_event_shape",
        ),
        Index("ix_claim_event_superseded", "tenant_id", "superseded_assertion_id"),
    )


class MemoryClaimLifecycleEvent(Base):
    """An immutable record of one assertion state transition."""

    __tablename__ = "memory_claim_lifecycle_events"

    event_id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True)
    workspace_id: Mapped[str | None] = mapped_column(String, nullable=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True)
    memory_domain: Mapped[str] = mapped_column(String, nullable=False)
    assertion_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    from_state: Mapped[str | None] = mapped_column(String, nullable=True)
    to_state: Mapped[str] = mapped_column(String, nullable=False)
    reason: Mapped[str | None] = mapped_column(String, nullable=True)
    authority_decision_id: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("event_id", "tenant_id", name="uq_claim_lifecycle_id_tenant"),
        ForeignKeyConstraint(
            ["assertion_id", "tenant_id"],
            ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
            name="fk_claim_lifecycle_assertion_scope",
            ondelete="RESTRICT",
        ),
        _enum_check("to_state", AssertionState, "ck_claim_lifecycle_to_state"),
        Index("ix_claim_lifecycle_assertion", "tenant_id", "assertion_id"),
    )


class MemoryClaimDerivation(Base):
    """Provenance/evidence joining an assertion to its extraction job, source
    span, extractor/schema/policy versions, Engine identity and correlation
    group. Engine identity is provenance only."""

    __tablename__ = "memory_claim_derivations"

    derivation_id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True)
    workspace_id: Mapped[str | None] = mapped_column(String, nullable=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True)
    memory_domain: Mapped[str] = mapped_column(String, nullable=False)

    assertion_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    job_id: Mapped[str] = mapped_column(String, nullable=False, index=True)

    source_span: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    extractor_impl_version: Mapped[str] = mapped_column(String, nullable=False)
    extraction_schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    policy_epoch: Mapped[str] = mapped_column(String, nullable=False)

    provider_id: Mapped[str | None] = mapped_column(String, nullable=True)
    model_id: Mapped[str | None] = mapped_column(String, nullable=True)
    model_digest: Mapped[str | None] = mapped_column(String, nullable=True)
    router_decision: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    validation_evidence: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    correlation_group: Mapped[str | None] = mapped_column(String, nullable=True, index=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("derivation_id", "tenant_id", name="uq_claim_derivation_id_tenant"),
        ForeignKeyConstraint(
            ["assertion_id", "tenant_id"],
            ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
            name="fk_claim_derivation_assertion_scope",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["job_id", "tenant_id"],
            ["memory_claim_extraction_jobs.job_id", "memory_claim_extraction_jobs.tenant_id"],
            name="fk_claim_derivation_job_scope",
            ondelete="RESTRICT",
        ),
        Index("ix_claim_derivation_assertion", "tenant_id", "assertion_id"),
    )


class MemoryClaimProjectionOutbox(Base):
    """Transactional outbox (option A): projection intents inserted in the same
    transaction as the assertions they describe."""

    __tablename__ = "memory_claim_projection_outbox"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True)
    workspace_id: Mapped[str | None] = mapped_column(String, nullable=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True)
    memory_domain: Mapped[str] = mapped_column(String, nullable=False)
    assertion_id: Mapped[str] = mapped_column(String, nullable=False, index=True)

    target: Mapped[str] = mapped_column(String, nullable=False)
    operation: Mapped[str] = mapped_column(String, nullable=False)
    point_identity: Mapped[str] = mapped_column(String, nullable=False)
    embedding_space_id: Mapped[str | None] = mapped_column(String, nullable=True)
    generation: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))
    payload: Mapped[Any | None] = mapped_column(JSON, nullable=True)

    state: Mapped[str] = mapped_column(
        String, nullable=False, server_default=OutboxState.PENDING.value
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    lease_owner: Mapped[str | None] = mapped_column(String, nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    next_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["assertion_id", "tenant_id"],
            ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
            name="fk_claim_projection_assertion_scope",
            ondelete="RESTRICT",
        ),
        _enum_check("target", ProjectionTarget, "ck_claim_projection_target"),
        _enum_check("operation", ProjectionOp, "ck_claim_projection_op"),
        _enum_check("state", OutboxState, "ck_claim_projection_state"),
        Index("ix_claim_projection_claimable", "state", "next_retry_at"),
    )


class MemoryClaimEmbeddingJob(Base):
    """Durable deferred embedding work for an ACTIVE assertion."""

    __tablename__ = "memory_claim_embedding_jobs"

    embed_job_id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True)
    workspace_id: Mapped[str | None] = mapped_column(String, nullable=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True)
    memory_domain: Mapped[str] = mapped_column(String, nullable=False)
    assertion_id: Mapped[str] = mapped_column(String, nullable=False, index=True)

    source_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    source_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("1")
    )
    embedding_space_id: Mapped[str | None] = mapped_column(String, nullable=True)

    state: Mapped[str] = mapped_column(String, nullable=False, server_default=JobState.QUEUED.value)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("5"))
    lease_owner: Mapped[str | None] = mapped_column(String, nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    next_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error_class: Mapped[str] = mapped_column(
        String, nullable=False, server_default=ErrorClass.NONE.value
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["assertion_id", "tenant_id"],
            ["memory_claim_assertions.assertion_id", "memory_claim_assertions.tenant_id"],
            name="fk_claim_embed_assertion_scope",
            ondelete="RESTRICT",
        ),
        _enum_check("state", JobState, "ck_claim_embed_state"),
        _enum_check("error_class", ErrorClass, "ck_claim_embed_error_class"),
        Index("ix_claim_embed_claimable", "state", "next_retry_at"),
    )


class MemoryClaimErasureEvent(Base):
    """Durable erasure request written atomically with a source Memory forget.

    The canonical source-forget transaction (MemoryStore.erase) inserts one
    scoped, idempotent event here — a *request*, not a claim-authority mutation,
    so the ordinary runtime role only needs INSERT. A least-privilege maintenance
    worker consumes it and propagates erasure across the claim substrate, so an
    erasure can never be lost to a crash and always wins its races against
    extraction, embedding, projection, retry and replay.
    """

    __tablename__ = "memory_claim_erasure_events"

    erasure_id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_id)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True)
    workspace_id: Mapped[str | None] = mapped_column(String, nullable=True)
    agent_id: Mapped[str | None] = mapped_column(String, nullable=True)
    memory_domain: Mapped[str] = mapped_column(String, nullable=False)

    source_memory_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    state: Mapped[str] = mapped_column(
        String, nullable=False, server_default=OutboxState.PENDING.value
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    lease_owner: Mapped[str | None] = mapped_column(String, nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    next_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    report: Mapped[Any | None] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    propagated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        # One erasure request per source per scope; re-requesting is idempotent.
        UniqueConstraint("tenant_id", "source_memory_id", name="uq_claim_erasure_source"),
        _enum_check("state", OutboxState, "ck_claim_erasure_state"),
        Index("ix_claim_erasure_claimable", "state", "next_retry_at"),
    )


class MemoryClaimProjectionState(Base):
    """Per-point projection delivery cursor (ADR-0068 §5.7; production-evidence
    blocker 4).

    Records, for each Qdrant point, the highest projection-outbox ``id`` already
    applied to the external store. The outbox ``id`` is a monotonic, append-only
    autoincrement, so a larger id is a strictly later intent. A delivery locks this
    row FOR UPDATE *across* the external Qdrant call, so all deliveries for one
    point are serialized while different points proceed concurrently; an
    out-of-order or crash-retried intent whose id is below the applied cursor is
    refused before it can touch Qdrant, so a deleted/erased/superseded point can
    never be resurrected by a stale UPSERT landing after a newer DELETE.
    """

    __tablename__ = "memory_claim_projection_state"

    point_id: Mapped[str] = mapped_column(String, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True)
    workspace_id: Mapped[str | None] = mapped_column(String, nullable=True)
    last_applied_seq: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    last_op: Mapped[str] = mapped_column(String, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (_enum_check("last_op", ProjectionOp, "ck_claim_projection_state_op"),)


#: Foreign-key dependency order; migration 0117 creates these in this order and
#: drops them in reverse. Parents precede children.
CLAIM_TABLES = (
    MemoryClaimExtractionJob.__table__,
    MemorySemanticFact.__table__,
    MemoryClaimAssertion.__table__,
    MemoryClaimAuthorityDecision.__table__,
    MemoryClaimSupersessionEvent.__table__,
    MemoryClaimLifecycleEvent.__table__,
    MemoryClaimDerivation.__table__,
    MemoryClaimProjectionOutbox.__table__,
    MemoryClaimEmbeddingJob.__table__,
    MemoryClaimErasureEvent.__table__,
    # No FK dependents, so it is created last and dropped first.
    MemoryClaimProjectionState.__table__,
)

#: All memory_claim_* table names, for the ACL inventory registration.
CLAIM_TABLE_NAMES = tuple(table.name for table in CLAIM_TABLES)
