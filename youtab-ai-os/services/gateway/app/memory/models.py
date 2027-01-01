"""SQLAlchemy models for the durable memory layers.

Tables (one per durable layer in the hierarchy)
------------------------------------------------
- memory_episodic    — timestamped events (chat turns, call segments, tool results, observations)
- memory_semantic    — facts about entities + the entity registry itself
- memory_procedural  — learned procedures (sequences of actions that worked)
- memory_reflective  — higher-order beliefs derived from episodic memory
- memory_audit       — append-only audit trail of every memory write/read
- memory_outbox      — Postgres → Qdrant outbox for the vector mirror
- memory_short_term  — short-term episodic per active run (no embedding; promoted on close)

Notes
-----
* Embeddings are stored as JSON arrays for portability. Postgres pgvector
  is preferred when the extension is present; the Alembic migration creates
  the column with a JSON type and adds an *optional* pgvector column on the
  side via raw SQL when the extension is detected.
* Tenancy is enforced at the *bus* layer today; row-level security policies
  are deferred to Phase 8 (security hardening).
* The schema is **additive**: the legacy ``memory_records`` table from
  ``app.db.models`` is left intact so the chat endpoint keeps working
  through the deprecation window.

Phase 6.1.1 addition: every durable memory row carries a foundational
``cognitive_category`` column (the 8-value enum from ADR 0008). This is
the anti-collapse invariant — engineering kinds (in
``app.db.cognitive_memory_models``) overlay on top but NEVER replace the
foundational category.
"""

from __future__ import annotations

from app.db.database import Base
from app.memory.tombstone import LIFECYCLE_STATES, STATE_ACTIVE, STATE_FORGOTTEN
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)


def _lifecycle_state_check(table: str) -> CheckConstraint:
    """CHECK pinning ``memory_lifecycle_state`` to the known domain."""
    allowed = ", ".join(f"'{state}'" for state in LIFECYCLE_STATES)
    return CheckConstraint(
        f"memory_lifecycle_state IN ({allowed})",
        name=f"ck_{table}_lifecycle_state",
    )


def _tombstone_shape_check(table: str) -> CheckConstraint:
    """CHECK making a half-written tombstone structurally impossible.

    Same all-or-nothing shape as ``ck_youtab_chat_thread_tombstone_shape``
    (migration 0044): the state and all three tombstone columns move
    together, or none of them do. A crash midway through the erasure
    transaction therefore cannot leave a row that *claims* to be forgotten
    without a recorded erasure time — the row either commits erased or does
    not commit at all.
    """
    return CheckConstraint(
        f"(memory_lifecycle_state = '{STATE_FORGOTTEN}' "
        "AND forgotten_at IS NOT NULL "
        "AND tombstone_id IS NOT NULL "
        "AND content_erased_at IS NOT NULL) "
        f"OR (memory_lifecycle_state <> '{STATE_FORGOTTEN}' "
        "AND forgotten_at IS NULL "
        "AND tombstone_id IS NULL "
        "AND content_erased_at IS NULL)",
        name=f"ck_{table}_tombstone_shape",
    )


def _tombstone_columns() -> tuple[Column, ...]:
    """The erasure substrate carried by every tombstoneable memory table.

    ``memory_lifecycle_state`` is the exclusion discriminator every read path
    filters on; the other three are the disposition record. Defaults keep the
    columns additive — existing rows read back as ``active`` with no
    tombstone, which is exactly what they are.
    """
    return (
        Column(
            "memory_lifecycle_state",
            String(16),
            nullable=False,
            server_default=STATE_ACTIVE,
            default=STATE_ACTIVE,
        ),
        Column("forgotten_at", DateTime(timezone=True), nullable=True),
        Column("tombstone_id", String(64), nullable=True),
        Column("content_erased_at", DateTime(timezone=True), nullable=True),
    )


# ---------------------------------------------------------------------------
# Immutable authority evidence
# ---------------------------------------------------------------------------


class MemoryAuthorityDecision(Base):
    """Append-only admission evidence linked by every governed durable write."""

    __tablename__ = "memory_authority_decisions"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)
    agent_id = Column(String, nullable=True, index=True)
    workspace_id = Column(String(128), nullable=True, index=True)
    membership_id = Column(String(128), nullable=True)
    membership_generation = Column(Integer, nullable=True)
    workspace_authorization_version = Column(Integer, nullable=True)
    workspace_epoch = Column(Integer, nullable=True)
    operation = Column(String(32), nullable=False)
    purpose = Column(String(64), nullable=False)
    consent_basis = Column(String(64), nullable=False)
    retention_class = Column(String(64), nullable=False)
    retention_expires_at = Column(DateTime(timezone=True), nullable=True)
    source_surface = Column(String(64), nullable=False)
    grant_reference = Column(String(192), nullable=True)
    actor_id = Column(String(128), nullable=False)
    correlation_id = Column(String(128), nullable=False)
    policy_epoch = Column(String(128), nullable=False)
    consent_epoch = Column(Integer, nullable=False)
    decision = Column(String(32), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        CheckConstraint(
            "decision IN ('allow','legacy_unresolved')",
            name="ck_memory_authority_decision_kind",
        ),
        CheckConstraint(
            "(decision = 'allow' AND consent_epoch >= 1) OR "
            "(decision = 'legacy_unresolved' AND consent_epoch = 0)",
            name="ck_memory_authority_decision_epoch",
        ),
        CheckConstraint(
            "(decision = 'allow' AND grant_reference IS NOT NULL) OR "
            "(decision = 'legacy_unresolved' AND grant_reference IS NULL)",
            name="ck_memory_authority_grant_reference",
        ),
        CheckConstraint(
            "(decision = 'allow' AND purpose <> 'legacy_unresolved' "
            "AND consent_basis <> 'legacy_unresolved' "
            "AND retention_class <> 'legacy_unresolved' "
            "AND policy_epoch <> 'legacy-unresolved') OR "
            "(decision = 'legacy_unresolved' AND purpose = 'legacy_unresolved' "
            "AND consent_basis = 'legacy_unresolved' "
            "AND retention_class = 'legacy_unresolved' "
            "AND policy_epoch = 'legacy-unresolved')",
            name="ck_memory_authority_decision_domains",
        ),
        CheckConstraint(
            "operation IN ('write','reflect','delete')",
            name="ck_memory_authority_operation",
        ),
        CheckConstraint(
            "purpose IN ('personal_continuity','conversation_continuity',"
            "'call_continuity','reflection','consolidation','lifecycle','legacy_unresolved')",
            name="ck_memory_authority_purpose",
        ),
        CheckConstraint(
            "consent_basis IN ('explicit_user_action','explicit_voice_memory_grant',"
            "'authenticated_interaction','verified_call_session','inherited_source_grant',"
            "'governed_maintenance',"
            "'legacy_unresolved')",
            name="ck_memory_authority_consent_basis",
        ),
        CheckConstraint(
            "retention_class IN ('user_managed','standard','session','source_bounded',"
            "'legacy_unresolved')",
            name="ck_memory_authority_retention_class",
        ),
        CheckConstraint(
            "(workspace_id IS NULL AND membership_id IS NULL "
            "AND membership_generation IS NULL "
            "AND workspace_authorization_version IS NULL AND workspace_epoch IS NULL) OR "
            "(workspace_id IS NOT NULL AND membership_id IS NOT NULL "
            "AND membership_generation >= 1 "
            "AND workspace_authorization_version >= 1 AND workspace_epoch >= 1)",
            name="ck_memory_authority_workspace_shape",
        ),
        Index(
            "ix_memory_authority_principal_purpose",
            "tenant_id",
            "user_id",
            "purpose",
            "created_at",
        ),
        UniqueConstraint("id", "tenant_id", name="uq_memory_authority_decision_scope"),
    )


class MemoryCanonicalIdentity(Base):
    """Database authority preventing ambiguous IDs across Memory kinds."""

    __tablename__ = "memory_canonical_identity"

    memory_id = Column(String, primary_key=True)
    tenant_id = Column(String, nullable=False, index=True)
    memory_kind = Column(String, nullable=False)

    __table_args__ = (
        CheckConstraint(
            "memory_kind IN ('episodic','reflective','short_term','semantic','procedural')",
            name="ck_memory_canonical_identity_kind",
        ),
    )


# ---------------------------------------------------------------------------
# Single-consumption reflection continuation authority
# ---------------------------------------------------------------------------


class MemoryReflectionGrantConsumption(Base):
    """Durable at-most-once claim and idempotent result for one signed cursor."""

    __tablename__ = "memory_reflection_grant_consumptions"

    cursor_digest = Column(String(64), primary_key=True)
    tenant_id = Column(String(128), nullable=False, index=True)
    user_id = Column(String(128), nullable=True, index=True)
    workspace_id = Column(String(128), nullable=True, index=True)
    authorization_id = Column(String(128), nullable=False, index=True)
    request_digest = Column(String(64), nullable=False)
    status = Column(String(16), nullable=False)
    execution_phase = Column(String(32), nullable=False)
    execution_owner = Column(String(64), nullable=False)
    lease_expires_at = Column(DateTime(timezone=True), nullable=True)
    heartbeat_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    provider_checkpoint = Column(JSON, nullable=True)
    result = Column(JSON, nullable=True)
    failure_code = Column(String(128), nullable=True)
    claimed_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        CheckConstraint(
            "status IN ('processing','completed','failed')",
            name="ck_memory_reflection_grant_consumption_status",
        ),
        CheckConstraint(
            "execution_phase IN "
            "('claimed','provider_started','provider_completed','effect_committed')",
            name="ck_memory_reflection_grant_consumption_phase",
        ),
        CheckConstraint(
            "(status = 'processing' AND result IS NULL AND failure_code IS NULL "
            "AND completed_at IS NULL AND lease_expires_at IS NOT NULL "
            "AND ((execution_phase IN ('claimed','provider_started') "
            "AND provider_checkpoint IS NULL) OR "
            "(execution_phase = 'provider_completed' AND provider_checkpoint IS NOT NULL))) OR "
            "(status = 'completed' AND result IS NOT NULL AND failure_code IS NULL "
            "AND completed_at IS NOT NULL AND lease_expires_at IS NULL "
            "AND execution_phase = 'effect_committed' AND provider_checkpoint IS NOT NULL) OR "
            "(status = 'failed' AND result IS NULL AND failure_code IS NOT NULL "
            "AND completed_at IS NOT NULL AND lease_expires_at IS NULL)",
            name="ck_memory_reflection_grant_consumption_shape",
        ),
    )


# ---------------------------------------------------------------------------
# Episodic — "what happened"
# ---------------------------------------------------------------------------


class MemoryEpisodic(Base):
    __tablename__ = "memory_episodic"

    id = Column(String, primary_key=True)
    tenant_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)
    agent_id = Column(String, nullable=True, index=True)
    run_id = Column(String, nullable=True, index=True)
    parent_id = Column(String, nullable=True, index=True)
    authority_decision_id = Column(
        String(64),
        nullable=False,
        index=True,
    )

    source = Column(String, nullable=False)  # EventSource enum value
    content = Column(Text, nullable=False)  # post-redaction
    content_raw_ref = Column(String, nullable=True)  # vault pointer when redacted
    # none_as_null: an unembedded row stores SQL NULL (not JSON ``null``) so the
    # ADR-0052 constraint below — "a vector implies a non-null space id" — reads
    # absence of a vector correctly instead of seeing a JSON null literal.
    embedding = Column(JSON(none_as_null=True), nullable=True)  # list[float], dim per config
    # ADR-0052: the embedding space this vector belongs to. Nullable so legacy
    # and unembedded rows persist, but a vector without a space id can never be
    # committed (see the CheckConstraint below) — that is what stops a vector
    # from one engine/model being cosine-compared against another by accident.
    embedding_space_id = Column(String, nullable=True, index=True)

    occurred_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    last_accessed_at = Column(DateTime(timezone=True), nullable=True)
    access_count = Column(Integer, default=0, nullable=False)

    importance = Column(Float, nullable=False, default=0.0)
    confidence = Column(Float, nullable=False, default=1.0)

    tags = Column(JSON, default=list, nullable=False)  # list[str]
    entities = Column(JSON, default=list, nullable=False)  # list[str] — entity ids
    pii_flags = Column(JSON, default=list, nullable=False)
    redaction_state = Column(String, default="none", nullable=False)
    decay_floor = Column(Float, default=0.0, nullable=False)
    pinned = Column(Boolean, default=False, nullable=False)

    provenance = Column(JSON, default=dict, nullable=False)
    reflected_into = Column(JSON, default=list, nullable=False)  # list[uuid] of reflections

    # Phase 6.1.1 — foundational cognitive category (ADR 0008, anti-collapse
    # invariant). Required on every memory row. The 8-value enum is the
    # canonical source of truth for foundational cognition; engineering kinds
    # (in ``app.db.cognitive_memory_models``) overlay on top but NEVER replace
    # this column. Backfilled to "episodic" by migration 0023.
    cognitive_category = Column(String, nullable=False, server_default="episodic")

    # Erasure substrate (migration 0072). ``soft_forget`` used to write an
    # audit row and mutate nothing; these columns are what make a forgotten
    # memory actually gone. See :mod:`app.memory.tombstone`.
    (
        memory_lifecycle_state,
        forgotten_at,
        tombstone_id,
        content_erased_at,
    ) = _tombstone_columns()

    __table_args__ = (
        Index("ix_memory_episodic_tenant_time", "tenant_id", "occurred_at"),
        Index("ix_memory_episodic_agent_run", "agent_id", "run_id"),
        Index("ix_memory_episodic_tenant_category", "tenant_id", "cognitive_category"),
        Index(
            "ix_memory_episodic_tenant_lifecycle",
            "tenant_id",
            "memory_lifecycle_state",
        ),
        _lifecycle_state_check("memory_episodic"),
        _tombstone_shape_check("memory_episodic"),
        # ADR-0052 invariant: a vector implies a non-null space id. A stored
        # vector must always be attributable to a space so recall can refuse to
        # compare across spaces.
        CheckConstraint(
            "embedding IS NULL OR embedding_space_id IS NOT NULL",
            name="ck_memory_episodic_vector_has_space",
        ),
        ForeignKeyConstraint(
            ["authority_decision_id", "tenant_id"],
            ["memory_authority_decisions.id", "memory_authority_decisions.tenant_id"],
            name="fk_memory_episodic_authority_scope",
            ondelete="RESTRICT",
        ),
    )


# ---------------------------------------------------------------------------
# Semantic — entities + facts (triple store)
# ---------------------------------------------------------------------------


class MemoryEntity(Base):
    __tablename__ = "memory_entities"

    id = Column(String, primary_key=True)
    tenant_id = Column(String, nullable=False, index=True)
    # Creation authority is needed before the first semantic parent exists.
    # Parent-scoped RLS still grants every legitimate shared semantic reader;
    # these columns do not collapse a concept to one permanent owner.
    owner_user_id = Column(String, nullable=True, index=True)
    owner_agent_id = Column(String, nullable=True, index=True)
    workspace_id = Column(String(128), nullable=True, index=True)
    name = Column(String, nullable=False, index=True)
    kind = Column(
        String, nullable=False
    )  # "person" | "org" | "place" | "product" | "concept" | ...
    description = Column(Text, nullable=True)
    embedding = Column(JSON, nullable=True)
    aliases = Column(JSON, default=list, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    last_seen_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_memory_entities_tenant_kind_name", "tenant_id", "kind", "name", unique=True),
    )


class MemorySemantic(Base):
    """A single subject-predicate-object triple, with confidence and validity range."""

    __tablename__ = "memory_semantic"

    id = Column(String, primary_key=True)
    tenant_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)
    agent_id = Column(String, nullable=True, index=True)
    workspace_id = Column(String(128), nullable=True, index=True)
    authority_decision_id = Column(String(64), nullable=True, index=True)
    governance_state = Column(String(24), nullable=False, server_default="unresolved")

    subject_id = Column(String, ForeignKey("memory_entities.id"), nullable=False, index=True)
    predicate = Column(String, nullable=False, index=True)
    object_id = Column(String, ForeignKey("memory_entities.id"), nullable=True, index=True)
    object_literal = Column(Text, nullable=True)  # for non-entity values (numbers, free text)

    embedding = Column(JSON, nullable=True)

    valid_from = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    valid_to = Column(DateTime(timezone=True), nullable=True)

    confidence = Column(Float, default=1.0, nullable=False)
    importance = Column(Float, default=0.5, nullable=False)
    superseded_by = Column(String, nullable=True)
    sources = Column(JSON, default=list, nullable=False)  # list[uuid] of episodic sources

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    last_accessed_at = Column(DateTime(timezone=True), nullable=True)
    access_count = Column(Integer, default=0, nullable=False)

    # Phase 6.1.1 — foundational cognitive category. Backfilled to "semantic".
    cognitive_category = Column(String, nullable=False, server_default="semantic")

    (memory_lifecycle_state, forgotten_at, tombstone_id, content_erased_at) = _tombstone_columns()

    __table_args__ = (
        Index("ix_memory_semantic_tenant_category", "tenant_id", "cognitive_category"),
        Index(
            "ix_memory_semantic_governed_recall",
            "tenant_id",
            "user_id",
            "governance_state",
            "created_at",
        ),
        _lifecycle_state_check("memory_semantic"),
        _tombstone_shape_check("memory_semantic"),
        CheckConstraint(
            "governance_state IN ('unresolved', 'admitted', 'quarantined')",
            name="ck_memory_semantic_governance_state",
        ),
    )


# ---------------------------------------------------------------------------
# Procedural — "how to do things"
# ---------------------------------------------------------------------------


class MemoryProcedure(Base):
    __tablename__ = "memory_procedural"

    id = Column(String, primary_key=True)
    tenant_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)
    agent_id = Column(String, nullable=True, index=True)
    workspace_id = Column(String(128), nullable=True, index=True)
    authority_decision_id = Column(String(64), nullable=True, index=True)
    governance_state = Column(String(24), nullable=False, server_default="unresolved")
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    version = Column(SmallInteger, default=1, nullable=False)

    steps = Column(JSON, nullable=False)  # ordered list of action descriptors
    sources = Column(JSON, default=list, nullable=False)
    embedding = Column(JSON, nullable=True)

    success_count = Column(Integer, default=0, nullable=False)
    failure_count = Column(Integer, default=0, nullable=False)
    importance = Column(Float, default=0.5, nullable=False)
    last_used_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    superseded_by = Column(String, nullable=True)

    # Phase 6.1.1 — foundational cognitive category. Backfilled to "procedural".
    cognitive_category = Column(String, nullable=False, server_default="procedural")

    (memory_lifecycle_state, forgotten_at, tombstone_id, content_erased_at) = _tombstone_columns()

    __table_args__ = (
        Index(
            "ix_memory_procedural_tenant_name",
            "tenant_id",
            "user_id",
            "agent_id",
            "workspace_id",
            "name",
            "version",
            unique=True,
            postgresql_nulls_not_distinct=True,
        ),
        Index("ix_memory_procedural_tenant_category", "tenant_id", "cognitive_category"),
        Index(
            "ix_memory_procedural_governed_recall",
            "tenant_id",
            "user_id",
            "governance_state",
            "created_at",
        ),
        _lifecycle_state_check("memory_procedural"),
        _tombstone_shape_check("memory_procedural"),
        CheckConstraint(
            "governance_state IN ('unresolved', 'admitted', 'quarantined')",
            name="ck_memory_procedural_governance_state",
        ),
    )


# ---------------------------------------------------------------------------
# Reflective — higher-order beliefs derived from episodic memory
# ---------------------------------------------------------------------------


class MemoryReflection(Base):
    __tablename__ = "memory_reflective"

    id = Column(String, primary_key=True)
    tenant_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=True, index=True)
    agent_id = Column(String, nullable=True, index=True)
    authority_decision_id = Column(
        String(64),
        nullable=False,
        index=True,
    )

    question = Column(Text, nullable=True)
    insight = Column(Text, nullable=False)
    # none_as_null: see MemoryEpisodic.embedding — absence stores SQL NULL.
    embedding = Column(JSON(none_as_null=True), nullable=True)
    # ADR-0052: see MemoryEpisodic.embedding_space_id.
    embedding_space_id = Column(String, nullable=True, index=True)

    source_ids = Column(JSON, default=list, nullable=False)  # list[uuid] of episodic sources
    parent_reflection_id = Column(String, nullable=True, index=True)

    importance = Column(Float, default=0.7, nullable=False)
    confidence = Column(Float, default=0.7, nullable=False)
    horizon_hours = Column(Integer, default=168, nullable=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    last_accessed_at = Column(DateTime(timezone=True), nullable=True)
    access_count = Column(Integer, default=0, nullable=False)

    # Phase 6.1.1 — foundational cognitive category. Reflections are higher-
    # order semantic beliefs per memory.md, so the backfill assigns "semantic".
    cognitive_category = Column(String, nullable=False, server_default="semantic")

    # Erasure substrate (migration 0072). A reflection is a durable, recallable
    # memory in its own right — ``fetch_reflection_candidates`` feeds the same
    # recall pool as episodic — so it carries the same tombstone.
    (
        memory_lifecycle_state,
        forgotten_at,
        tombstone_id,
        content_erased_at,
    ) = _tombstone_columns()

    __table_args__ = (
        Index("ix_memory_reflective_tenant_category", "tenant_id", "cognitive_category"),
        Index(
            "ix_memory_reflective_tenant_lifecycle",
            "tenant_id",
            "memory_lifecycle_state",
        ),
        _lifecycle_state_check("memory_reflective"),
        _tombstone_shape_check("memory_reflective"),
        # ADR-0052 invariant: a vector implies a non-null space id.
        CheckConstraint(
            "embedding IS NULL OR embedding_space_id IS NOT NULL",
            name="ck_memory_reflective_vector_has_space",
        ),
        ForeignKeyConstraint(
            ["authority_decision_id", "tenant_id"],
            ["memory_authority_decisions.id", "memory_authority_decisions.tenant_id"],
            name="fk_memory_reflective_authority_scope",
            ondelete="RESTRICT",
        ),
    )


# ---------------------------------------------------------------------------
# Short-term — ephemeral per-run buffer (no embedding; recency-only retrieval)
# ---------------------------------------------------------------------------


class MemoryShortTerm(Base):
    __tablename__ = "memory_short_term"

    id = Column(String, primary_key=True)
    authority_decision_id = Column(
        String(64),
        nullable=False,
        index=True,
    )
    tenant_id = Column(String, nullable=False, index=True)
    # Kept on the row (rather than inferred from run_id) so PostgreSQL can
    # enforce the same exact NULL-safe principal binding as durable episodic
    # and reflective Memory.
    user_id = Column(String, nullable=True, index=True)
    agent_id = Column(String, nullable=True, index=True)
    run_id = Column(String, nullable=False, index=True)
    seq = Column(Integer, nullable=False)
    role = Column(String, nullable=False)  # "user" | "assistant" | "tool" | "system"
    content = Column(Text, nullable=False)
    occurred_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    promoted_to_episodic_id = Column(String, nullable=True, index=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["authority_decision_id", "tenant_id"],
            ["memory_authority_decisions.id", "memory_authority_decisions.tenant_id"],
            name="fk_memory_short_term_authority_scope",
            ondelete="RESTRICT",
        ),
    )


# ---------------------------------------------------------------------------
# Audit + outbox
# ---------------------------------------------------------------------------


class MemoryAudit(Base):
    __tablename__ = "memory_audit"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tenant_id = Column(String, nullable=False, index=True)
    actor = Column(String, nullable=False)  # user_id or agent_id
    action = Column(String, nullable=False)  # "remember" | "recall" | "forget" | "reflect" | ...
    target_kind = Column(String, nullable=True)
    target_id = Column(String, nullable=True, index=True)
    authority_decision_id = Column(
        String(64),
        nullable=True,
        index=True,
    )
    occurred_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    details = Column(JSON, default=dict, nullable=False)
    prev_hash = Column(String, nullable=True)  # hash-chained for tamper evidence (Phase 8)
    hash = Column(String, nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["authority_decision_id", "tenant_id"],
            ["memory_authority_decisions.id", "memory_authority_decisions.tenant_id"],
            name="fk_memory_audit_authority_scope",
            ondelete="RESTRICT",
        ),
    )


class MemoryOutbox(Base):
    """Outbox row: Postgres-side write that needs mirroring to Qdrant.

    A worker drains this table and upserts into the matching Qdrant
    collection. Idempotent on (kind, target_id).
    """

    __tablename__ = "memory_outbox"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tenant_id = Column(String, nullable=False, index=True)
    kind = Column(String, nullable=False)  # MemoryKind value
    target_id = Column(String, nullable=False, index=True)
    authority_decision_id = Column(
        String(64),
        nullable=True,
        index=True,
    )
    operation = Column(String, nullable=False)  # "upsert" | "delete"
    payload = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    processed_at = Column(DateTime(timezone=True), nullable=True)
    refused_at = Column(DateTime(timezone=True), nullable=True)
    refusal_reason = Column(String(64), nullable=True)
    attempts = Column(Integer, default=0, nullable=False)
    last_error = Column(Text, nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["authority_decision_id", "tenant_id"],
            ["memory_authority_decisions.id", "memory_authority_decisions.tenant_id"],
            name="fk_memory_outbox_authority_scope",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "(refused_at IS NULL) = (refusal_reason IS NULL)",
            name="ck_memory_outbox_refusal_evidence_complete",
        ),
        CheckConstraint(
            "NOT (processed_at IS NOT NULL AND refused_at IS NOT NULL)",
            name="ck_memory_outbox_delivery_or_refusal",
        ),
    )


class MemoryGraphProjection(Base):
    """Rebuildable closure graph, keyed by the complete authority scope."""

    __tablename__ = "memory_graph_projection"
    tenant_id = Column(String, primary_key=True)
    user_id = Column(String, primary_key=True, default="")
    workspace_id = Column(String(128), primary_key=True, default="")
    authority_decision_id = Column(String(64), nullable=False)
    memory_kind = Column(String(24), primary_key=True)
    memory_id = Column(String, primary_key=True)
    lifecycle_state = Column(String(16), nullable=False)
    tombstone_id = Column(String, nullable=True)
    provenance_source_ids = Column(JSON, nullable=False, default=list)
    projected_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


class MemoryLegacyBackfillState(Base):
    """Durable resumable cursor for non-destructive legacy admission."""

    __tablename__ = "memory_legacy_backfill_state"
    job_name = Column(String(96), primary_key=True)
    memory_kind = Column(String(24), nullable=False)
    last_id = Column(String, nullable=True)
    scanned = Column(BigInteger, nullable=False, server_default="0")
    admitted = Column(BigInteger, nullable=False, server_default="0")
    unresolved = Column(BigInteger, nullable=False, server_default="0")
    completed_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        CheckConstraint(
            "memory_kind IN ('semantic', 'procedural')",
            name="ck_memory_backfill_kind",
        ),
    )


class MemoryLegacyOwnershipQuarantine(Base):
    """Retained evidence for legacy rows whose authority cannot be proven."""

    __tablename__ = "memory_legacy_ownership_quarantine"
    memory_kind = Column(String(24), primary_key=True)
    memory_id = Column(String, primary_key=True)
    tenant_id = Column(String, nullable=False)
    reason = Column(String(64), nullable=False)
    source_ids = Column(JSON, nullable=False, default=list)
    observed_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
