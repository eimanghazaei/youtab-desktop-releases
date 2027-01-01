"""Phase 6.1 Commit 6.1.1 — ORM for the cognitive memory substrate.

Mirrors migration 0023. Two property tests in
``tests/cognitive/test_memory_schema.py`` keep this module, the
migration, and the canonical enums in ``app.memory.types`` in
lockstep:

1. ``test_cognitive_category_set_consistent_across_layers`` — the
   8-value set is identical across migration constant,
   ``MemoryCategory`` enum (when Phase 6.1.2 lands), and every ORM
   CheckConstraint.
2. ``test_engineering_kind_set_consistent_across_layers`` — the
   9-value set is identical across migration constant and ORM
   CheckConstraint.

Anti-collapse invariant (ADR 0008): the 8 cognitive categories are
foundational; the 9 engineering kinds are optional overlays that
compose on top of the foundational layer. Every ``MemoryEngineering``
row carries both ``engineering_kind`` and ``cognitive_category``.

High-signal preservation discipline (operator caution 2026-05-16):
preferences, architectural decisions, project context, and explicit
``force_persist`` rows survive compaction. Defaults at the column
level reflect this so the bus layer doesn't have to remember to
set them.

Bounded execution (operator invariant #5): all runtime limits live in
``app.memory.limits``. The ORM reflects only DB-enforced constraints
(CHECK on enums, NOT NULL on continuity-critical columns, no-pinning
constraint on emotional-contextual rows).

Reserved Tier-2 systems (3 stub tables) are exposed here for schema
completeness only. Per doctrine §16.5 + design doc §9, no Phase 6.1
code path writes to ``failure_signature_stub`` /
``recovery_strategy_stub`` / ``regression_signature_stub``. The
6.1.7 property test asserts this.
"""
from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    String,
    Text,
    false,
    func,
)

from app.db.database import Base


# ---------------------------------------------------------------------------
# Canonical enum sets — single source of truth for the ORM.
#
# Mirrored to migration 0023; kept in sync by property tests in
# tests/cognitive/test_memory_schema.py.
# ---------------------------------------------------------------------------

COGNITIVE_CATEGORIES: tuple[str, ...] = (
    "semantic",
    "episodic",
    "procedural",
    "project",
    "preference",
    "temporal",
    "relational",
    "emotional_contextual",
)
"""The 8 foundational cognitive categories (ADR 0008, design doc §4.1).

**Operator-locked 2026-05-16**: anti-collapse invariant — engineering
kinds NEVER replace these. Every memory row carries one of these
values as its foundational ``cognitive_category``.
"""

ENGINEERING_KINDS: tuple[str, ...] = (
    "repository",
    "operational",
    "failure",
    "reasoning_lineage",
    "architectural_decision",
    "deployment",
    "causal_event",
    "human_preference",
    "constraint_history",
)
"""The 9 optional engineering-kind overlays (ADR 0008, design doc §5.1)."""

ARTIFACT_KINDS: tuple[str, ...] = (
    "text",
    "document",
    "audio",
    "image",
    "video",
    "code",
    "structured",
)
"""The 7 multimodal artifact kinds (design doc §7.1)."""

CONSUMPTION_KINDS: tuple[str, ...] = (
    "recalled",
    "consolidated_from",
    "reflected_from",
    "cited_in_response",
    "used_in_plan_step",
    "fed_to_constraint_check",
    "supplied_artifact",
)
"""The 7 lineage-edge consumption kinds (design doc §6.1)."""

EMOTIONAL_SIGNAL_KINDS: tuple[str, ...] = (
    "interaction_tone",
    "frustration_indicator",
    "urgency_indicator",
    "conversational_pacing",
)
"""The 4 allow-listed emotional-contextual signal kinds (operator-
locked §14.1). Prohibited categories (deny-list per §14.2):

* psychological inference
* personality modeling
* hidden emotional-state prediction
* long-term mood profiling

Schema-enforced via CHECK constraint + Pydantic Literal.
"""

PROJECT_SCOPES: tuple[str, ...] = (
    "current_focus",
    "in_flight_work",
    "goal",
    "blocked_item",
    "completed",
)


def _check_in(column: str, values: tuple[str, ...], name: str) -> CheckConstraint:
    quoted = ", ".join(f"'{v}'" for v in sorted(values))
    return CheckConstraint(f"{column} IN ({quoted})", name=name)


# ---------------------------------------------------------------------------
# Engineering-kind overlay table.
# ---------------------------------------------------------------------------


class MemoryEngineering(Base):
    """Engineering-kind overlay row.

    Anti-collapse: every row also stores the foundational
    ``cognitive_category`` of its parent memory. The bus layer copies
    the parent's category at write time so reads do not need to JOIN
    back to find the foundational layer.

    ``force_persist`` defaults to FALSE. The application layer flips it
    to TRUE for engineering kinds in the continuity-critical set
    (``architectural_decision``, ``constraint_history``,
    ``human_preference``) before the row is committed.
    """

    __tablename__ = "memory_engineering"

    id = Column(String(64), primary_key=True)
    memory_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    engineering_kind = Column(String(32), nullable=False)
    cognitive_category = Column(String(32), nullable=False)
    payload = Column(JSON, nullable=False)
    force_persist = Column(Boolean, nullable=False, server_default=false())
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        _check_in("engineering_kind", ENGINEERING_KINDS, "ck_memory_engineering_kind"),
        _check_in(
            "cognitive_category",
            COGNITIVE_CATEGORIES,
            "ck_memory_engineering_category",
        ),
        Index(
            "ix_memory_engineering_tenant_kind_time",
            "tenant_id",
            "engineering_kind",
            "created_at",
        ),
        Index("ix_memory_engineering_memory", "memory_id"),
    )


# ---------------------------------------------------------------------------
# First-class lineage edges.
# ---------------------------------------------------------------------------


class MemoryLineageEdge(Base):
    """A directed edge ``source → consumer`` recording how memory
    flowed through the agent runtime.

    Lineage walks are bounded by
    :data:`app.memory.limits.MAX_LINEAGE_DEPTH` (default 8). Exceeding
    the bound raises :class:`app.memory.limits.LineageDepthExceeded`.
    """

    __tablename__ = "memory_lineage_edge"

    id = Column(String(64), primary_key=True)
    consumer_id = Column(String(64), nullable=False)
    source_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    consumption_kind = Column(String(32), nullable=False)
    agent_id = Column(String(64), nullable=True)
    run_id = Column(String(64), nullable=True)
    recorded_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        _check_in(
            "consumption_kind",
            CONSUMPTION_KINDS,
            "ck_memory_lineage_edge_kind",
        ),
        Index("ix_memory_lineage_edge_consumer", "consumer_id", "recorded_at"),
        Index("ix_memory_lineage_edge_source", "source_id", "recorded_at"),
        Index("ix_memory_lineage_edge_tenant", "tenant_id"),
    )


# ---------------------------------------------------------------------------
# Multimodal artifact association.
# ---------------------------------------------------------------------------


class MemoryArtifact(Base):
    """An artifact (binary blob / structured payload) attached to a
    memory row.

    Per-memory attachment count is bounded by
    :data:`app.memory.limits.MAX_ARTIFACTS_PER_MEMORY` (default 16);
    enforced at the bus layer with
    :class:`app.memory.limits.ArtifactCountExceeded`.
    """

    __tablename__ = "memory_artifact"

    id = Column(String(64), primary_key=True)
    memory_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    artifact_kind = Column(String(32), nullable=False)
    storage_ref = Column(String(1024), nullable=False)
    mime_type = Column(String(128), nullable=True)
    size_bytes = Column(BigInteger, nullable=True)
    # Renamed from ``metadata`` to avoid the SQLAlchemy DeclarativeBase
    # reserved attribute name. Column name in SQL stays as a sensible
    # ``artifact_metadata``.
    artifact_metadata = Column(JSON, nullable=False, server_default="{}")
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        _check_in("artifact_kind", ARTIFACT_KINDS, "ck_memory_artifact_kind"),
        Index("ix_memory_artifact_memory", "memory_id"),
        Index("ix_memory_artifact_tenant_kind", "tenant_id", "artifact_kind"),
    )


# ---------------------------------------------------------------------------
# First-class reflection links.
# ---------------------------------------------------------------------------


class MemoryReflectionLink(Base):
    """A typed edge from a source memory to a reflection row.

    Replaces the JSON ``reflected_into`` array on
    :class:`app.memory.models.MemoryEpisodic` for new writes; the
    legacy column is retained for backward compatibility through the
    Phase 6.1 → 6.4 transition.
    """

    __tablename__ = "memory_reflection_link"

    id = Column(String(64), primary_key=True)
    source_memory_id = Column(String(64), nullable=False)
    reflection_id = Column(String(64), nullable=False)
    tenant_id = Column(String(64), nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        Index("ix_memory_reflection_link_source", "source_memory_id"),
        Index("ix_memory_reflection_link_reflection", "reflection_id"),
        Index("ix_memory_reflection_link_tenant", "tenant_id"),
    )


# ---------------------------------------------------------------------------
# Preference rows — HIGH-SIGNAL PRESERVATION DEFAULTS APPLIED HERE.
# ---------------------------------------------------------------------------


class MemoryPreference(Base):
    """A user-preference cognitive-category row.

    **High-signal preservation defaults** (operator caution 2026-05-16):

    * ``force_persist`` defaults to TRUE — preferences bypass the
      :data:`app.memory.limits.IMPORTANCE_WRITE_THRESHOLD` write-time
      drop and survive the compaction sweep.
    * ``decay_floor`` defaults to 0.5 — composite scores cannot fall
      below this floor regardless of recency / access count, keeping
      preferences recoverable across long interaction droughts.

    The ``superseded_by`` chain allows the system to evolve a
    preference without losing the audit trail; ``revision_history``
    captures the chain compactly in JSON.
    """

    __tablename__ = "memory_preference"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=True)
    preference_axis = Column(String(128), nullable=False)
    value = Column(Text, nullable=False)
    confidence = Column(Float, nullable=False, server_default="1.0")
    provenance = Column(Text, nullable=True)
    superseded_by = Column(String(64), nullable=True)
    revision_history = Column(JSON, nullable=False, server_default="[]")
    decay_floor = Column(Float, nullable=False, server_default="0.5")
    force_persist = Column(Boolean, nullable=False, server_default="true")
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    last_accessed_at = Column(DateTime(timezone=True), nullable=True)
    access_count = Column(Integer, nullable=False, server_default="0")

    __table_args__ = (
        Index("ix_memory_preference_tenant_axis", "tenant_id", "preference_axis"),
        Index("ix_memory_preference_user", "user_id"),
    )


# ---------------------------------------------------------------------------
# Temporal rows — persistence layer; Phase 6.2 Timeline Intelligence
# Engine consumes.
# ---------------------------------------------------------------------------


class MemoryTemporal(Base):
    """A temporal cognitive-category row.

    Per operator answer to design-doc §23.2 Q4: Phase 6.1 owns the
    persistence layer; Phase 6.2 (Timeline Intelligence Engine) reads
    from this table without writing back to it directly.
    """

    __tablename__ = "memory_temporal"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    memory_id = Column(String(64), nullable=True)
    event_at = Column(DateTime(timezone=True), nullable=False)
    related_event_ids = Column(JSON, nullable=False, server_default="[]")
    temporal_anchor = Column(String(255), nullable=True)
    duration_seconds = Column(Integer, nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        Index("ix_memory_temporal_tenant_event_at", "tenant_id", "event_at"),
    )


# ---------------------------------------------------------------------------
# Relational evolution rows.
# ---------------------------------------------------------------------------


class MemoryRelationalEvolution(Base):
    """A time-stamped (subject, predicate, object) triple capturing
    how a relation evolves over time.

    Distinct from :class:`app.memory.models.MemorySemantic`: this table
    is dedicated to the *evolution* of relations (``valid_from`` /
    ``valid_to`` / ``superseded_by`` chain). The original triple store
    remains the single-snapshot canonical surface.
    """

    __tablename__ = "memory_relational_evolution"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    subject_entity_id = Column(String(64), nullable=False)
    predicate = Column(String(128), nullable=False)
    object_entity_id = Column(String(64), nullable=False)
    valid_from = Column(DateTime(timezone=True), nullable=False)
    valid_to = Column(DateTime(timezone=True), nullable=True)
    confidence = Column(Float, nullable=False, server_default="1.0")
    superseded_by = Column(String(64), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        Index(
            "ix_memory_relational_evolution_tenant_subject",
            "tenant_id",
            "subject_entity_id",
            "valid_from",
        ),
        Index(
            "ix_memory_relational_evolution_tenant_object",
            "tenant_id",
            "object_entity_id",
            "valid_from",
        ),
    )


# ---------------------------------------------------------------------------
# Emotional-contextual rows — GOVERNED per operator §14.
# ---------------------------------------------------------------------------


class MemoryEmotionalContextual(Base):
    """An emotional-contextual cognitive-category row.

    **Operator-locked governance discipline §14**:

    * ``signal_kind`` is constrained to the 4-value allow-list. The 4
      prohibited categories (psychological inference / personality
      modeling / hidden emotional-state prediction / long-term mood
      profiling) raise pydantic validation errors before reaching the
      DB.
    * ``ttl_at`` is REQUIRED; defaults to ``now() + 48h`` in the bus
      layer; hard-capped at 7 days via
      :data:`app.memory.limits.EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS`.
    * ``decay_floor`` is constrained at the DB layer to exactly 0.0
      (no pinning permitted — emotional signals always decay to
      nothing).
    """

    __tablename__ = "memory_emotional_contextual"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=True)
    signal_kind = Column(String(32), nullable=False)
    observed_at = Column(DateTime(timezone=True), nullable=False)
    evidence_refs = Column(JSON, nullable=False, server_default="[]")
    ttl_at = Column(DateTime(timezone=True), nullable=False)
    decay_floor = Column(Float, nullable=False, server_default="0.0")
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        _check_in(
            "signal_kind",
            EMOTIONAL_SIGNAL_KINDS,
            "ck_memory_emotional_contextual_signal_kind",
        ),
        CheckConstraint(
            "decay_floor = 0.0",
            name="ck_memory_emotional_contextual_no_pinning",
        ),
        Index(
            "ix_memory_emotional_contextual_tenant_ttl",
            "tenant_id",
            "ttl_at",
        ),
        Index(
            "ix_memory_emotional_contextual_user_observed",
            "user_id",
            "observed_at",
        ),
    )


# ---------------------------------------------------------------------------
# Project-scoped context links.
# ---------------------------------------------------------------------------


class MemoryProjectAssignment(Base):
    """A link from a memory row to a project-scoped context.

    Phase 6.1 owns the persistence; Phase 6.2 Timeline Intelligence
    Engine + Phase 7.6 Project Edit Mode consume.
    """

    __tablename__ = "memory_project_assignment"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    project_id = Column(String(64), nullable=False)
    memory_id = Column(String(64), nullable=False)
    scope = Column(String(32), nullable=False)
    summary = Column(Text, nullable=True)
    related_memories = Column(JSON, nullable=False, server_default="[]")
    last_active_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        _check_in("scope", PROJECT_SCOPES, "ck_memory_project_assignment_scope"),
        Index(
            "ix_memory_project_assignment_tenant_project",
            "tenant_id",
            "project_id",
        ),
        Index("ix_memory_project_assignment_memory", "memory_id"),
    )


# ---------------------------------------------------------------------------
# Compaction-job audit rows.
# ---------------------------------------------------------------------------


class MemoryCompactionAudit(Base):
    """Audit row for one compaction job run.

    ``high_signal_preserved`` is the operator's continuous-validation
    observability surface for the **"goal is high-signal memory, not
    minimal memory"** caution. Phase 8 dashboards will alert on
    suspicious drops in this counter (compaction over-filtering /
    pruning continuity-critical signal).
    """

    __tablename__ = "memory_compaction_audit"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    job_run_id = Column(String(64), nullable=False)
    started_at = Column(DateTime(timezone=True), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    rows_examined = Column(Integer, nullable=False, server_default="0")
    rows_compacted = Column(Integer, nullable=False, server_default="0")
    rows_forgotten = Column(Integer, nullable=False, server_default="0")
    high_signal_preserved = Column(Integer, nullable=False, server_default="0")
    summary = Column(JSON, nullable=False, server_default="{}")

    __table_args__ = (
        Index(
            "ix_memory_compaction_audit_tenant_started",
            "tenant_id",
            "started_at",
        ),
        Index("ix_memory_compaction_audit_job", "job_run_id"),
    )


# ---------------------------------------------------------------------------
# RESERVED Tier-2 stub tables. Phase 6.1.7 property test asserts zero
# writes from 6.1 code paths to these tables. Schema-only foundations.
# ---------------------------------------------------------------------------


class FailureSignatureStub(Base):
    """RESERVED — Tier-2 FailureMemory foundation. No production logic."""

    __tablename__ = "failure_signature_stub"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    signature_hash = Column(String(128), nullable=False)
    kind = Column(String(64), nullable=False)
    observed_count = Column(Integer, nullable=False, server_default="0")
    last_observed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        Index("ix_failure_signature_stub_tenant_kind", "tenant_id", "kind"),
    )


class RecoveryStrategyStub(Base):
    """RESERVED — Tier-2 recovery strategy foundation. No production logic."""

    __tablename__ = "recovery_strategy_stub"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    applies_to_kinds = Column(JSON, nullable=False, server_default="[]")
    steps = Column(JSON, nullable=False, server_default="[]")
    success_rate = Column(Float, nullable=False, server_default="0.0")
    sample_count = Column(Integer, nullable=False, server_default="0")
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        Index("ix_recovery_strategy_stub_tenant", "tenant_id"),
    )


class RegressionSignatureStub(Base):
    """RESERVED — Tier-2 regression signature foundation. No production logic."""

    __tablename__ = "regression_signature_stub"

    id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    regression_kind = Column(String(64), nullable=False)
    test_targets = Column(JSON, nullable=False, server_default="[]")
    observed_in_runs = Column(JSON, nullable=False, server_default="[]")
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        Index(
            "ix_regression_signature_stub_tenant_kind",
            "tenant_id",
            "regression_kind",
        ),
    )


# ---------------------------------------------------------------------------
# Phase 6.1.7 — RESERVED Tier-2 discipline lock.
#
# Doctrine §16.5 + design doc §9.2: the three stub classes below are
# RESERVED. No Phase 6.1 code path writes to them (asserted by
# tests/cognitive/test_failure_memory_reserved.py). Activation is held
# until validated operational pressure in a future Tier-2 phase,
# governed by a superseding ADR.
#
# Anti-shrink invariant: exactly 3 reserved stubs. A future Tier-2
# expansion that adds reserved seams must update this frozenset AND
# the property test atomically.
# ---------------------------------------------------------------------------


_RESERVED_TIER_2_CLASSES: frozenset[type] = frozenset({
    FailureSignatureStub,
    RecoveryStrategyStub,
    RegressionSignatureStub,
})
"""ORM classes that ship as SCHEMA FOUNDATIONS only.

Phase 6.1 code paths NEVER write to these tables. The property test
in ``tests/cognitive/test_failure_memory_reserved.py`` enforces this
invariant via AST + string scan across the entire
``services/gateway/app/memory/`` and
``services/gateway/app/cognitive/memory/`` source trees.

When Tier-2 FailureMemory eventually activates under operational
pressure (per doctrine §16.5), a superseding ADR removes the
discipline lock and the property test is updated atomically.
"""


_RESERVED_TIER_2_TABLE_NAMES: frozenset[str] = frozenset({
    "failure_signature_stub",
    "recovery_strategy_stub",
    "regression_signature_stub",
})
"""Mirror of :data:`_RESERVED_TIER_2_CLASSES` as table-name strings,
for raw-SQL-string scans in the property test."""


__all__ = [
    "ARTIFACT_KINDS",
    "COGNITIVE_CATEGORIES",
    "CONSUMPTION_KINDS",
    "EMOTIONAL_SIGNAL_KINDS",
    "ENGINEERING_KINDS",
    "FailureSignatureStub",
    "MemoryArtifact",
    "MemoryCompactionAudit",
    "MemoryEmotionalContextual",
    "MemoryEngineering",
    "MemoryLineageEdge",
    "MemoryPreference",
    "MemoryProjectAssignment",
    "MemoryReflectionLink",
    "MemoryRelationalEvolution",
    "MemoryTemporal",
    "PROJECT_SCOPES",
    "RecoveryStrategyStub",
    "RegressionSignatureStub",
    "_RESERVED_TIER_2_CLASSES",
    "_RESERVED_TIER_2_TABLE_NAMES",
]
