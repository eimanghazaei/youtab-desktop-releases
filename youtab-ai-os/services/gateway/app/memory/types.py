"""Domain types for the memory subsystem.

These are the *only* data shapes that cross the ``MemoryBus`` boundary.
Storage models (``app.memory.models``) are a private implementation detail.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4

from app.memory.authority import MemoryWriteAuthority
from app.office.scope import WorkspaceScope
from pydantic import BaseModel, ConfigDict, Field, model_validator


class MemoryKind(str, Enum):
    """The seven layers of the memory hierarchy.

    Defined in docs/architecture/memory.md §3. ``working`` and ``short_term``
    are ephemeral (Redis / Postgres without embeddings); the others are
    durable, embedded, and retrievable through ``recall``.
    """

    SENSORY = "sensory"
    WORKING = "working"
    SHORT_TERM = "short_term"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    REFLECTIVE = "reflective"


class EventSource(str, Enum):
    """What produced this memory event."""

    CHAT_TURN = "chat_turn"
    CALL_SEGMENT = "call_segment"
    TOOL_RESULT = "tool_result"
    OBSERVATION = "observation"
    USER_ASSERTION = "user_assertion"
    REFLECTION = "reflection"
    AGENT_PLAN = "agent_plan"
    SYSTEM = "system"


class RedactionState(str, Enum):
    NONE = "none"
    PARTIAL = "partial"  # PII redacted in content; original vaulted
    VAULTED = "vaulted"  # entire content vaulted, only metadata public
    REFUSED = "refused"  # write rejected for policy reasons


class MemoryScope(BaseModel):
    """Storage/query coordinates, not proof that an operation is authorized."""

    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(..., description="Org ID. Maps to Postgres app.current_tenant.")
    user_id: str | None = Field(None, description="Owning user, if applicable.")
    agent_id: str | None = Field(None, description="Owning agent, if applicable.")
    run_id: str | None = Field(None, description="Run / session correlation ID.")
    workspace: WorkspaceScope | None = Field(
        None,
        description="Server-resolved current workspace authority; never request data.",
    )

    @model_validator(mode="after")
    def workspace_matches_principal(self) -> MemoryScope:
        if self.workspace is not None and (
            self.workspace.tenant_id != self.tenant_id or self.workspace.user_id != self.user_id
        ):
            raise ValueError("Memory workspace must match the exact tenant and user scope")
        return self


class MemoryEvent(BaseModel):
    """An input to ``MemoryBus.remember``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scope: MemoryScope
    authority: MemoryWriteAuthority
    kind: MemoryKind = MemoryKind.EPISODIC
    source: EventSource = EventSource.OBSERVATION
    content: str = Field(..., min_length=1)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    importance_hint: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Optional override; if absent, the importance scorer assigns one.",
    )
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    entities: list[str] = Field(
        default_factory=list,
        description="Optional list of entity names mentioned in this memory.",
    )
    parent_id: UUID | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)


class MemoryRef(BaseModel):
    """A handle to a stored memory. Used by pin/forget/lineage."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    kind: MemoryKind
    tenant_id: str


class RecallContinuation(BaseModel):
    """Keyset cursor for another bounded pass over the same recall horizon.

    It is not authority. Tenant and owner still come from server scope, while
    ``query_fingerprint`` prevents accidentally continuing a different query.
    Exhaustion flags keep a completed kind from restarting at its newest row.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_fingerprint: str = Field(min_length=64, max_length=64)
    episodic_before_at: datetime | None = None
    episodic_before_id: str | None = None
    pending_episodic_ids: list[str] = Field(default_factory=list, max_length=1_000)
    episodic_exhausted: bool = False
    reflective_before_at: datetime | None = None
    reflective_before_id: str | None = None
    pending_reflective_ids: list[str] = Field(default_factory=list, max_length=1_000)
    reflective_exhausted: bool = False
    semantic_before_at: datetime | None = None
    semantic_before_id: str | None = None
    pending_semantic_ids: list[str] = Field(default_factory=list, max_length=1_000)
    semantic_exhausted: bool = False
    procedural_before_at: datetime | None = None
    procedural_before_id: str | None = None
    pending_procedural_ids: list[str] = Field(default_factory=list, max_length=1_000)
    procedural_exhausted: bool = False


class ReflectionContinuation(BaseModel):
    """Server-scope-bound work cursor for a later reflection stage.

    The cursor contains identifiers and offsets, never Memory content or
    authority. Every resumed read is re-scoped by the authenticated
    :class:`MemoryScope`; ``query_fingerprint`` binds the reflection intent and
    ``state_signature`` rejects client-side cursor mutation or cross-state
    replay.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_fingerprint: str = Field(min_length=64, max_length=64)
    state_signature: str = Field(
        min_length=64,
        max_length=64,
        description="Server HMAC over the complete continuation state.",
    )
    authorization_id: str = Field(min_length=1, max_length=128)
    authority_digest: str = Field(min_length=64, max_length=64)
    authority_consent_epoch: int = Field(ge=1)
    grant_horizon_hours: int = Field(ge=1)
    grant_max_questions: int = Field(ge=1)
    stages_remaining: int = Field(ge=0)
    renewal_required: bool = False
    renewal_reason: Literal["work_budget", "horizon_boundary"] | None = None
    renewable: bool = False
    window_start: datetime
    window_end: datetime
    remaining_horizon_hours: int = Field(0, ge=0)
    source_before_at: datetime | None = None
    source_before_id: str | None = None
    source_page_exhausted: bool = False
    pending_source_ids: list[str] = Field(default_factory=list, max_length=1_000)
    content_offsets: dict[str, int] = Field(default_factory=dict, max_length=1_000)
    content_hashes: dict[str, str] = Field(default_factory=dict, max_length=1_000)
    repeat_source_ids: list[str] = Field(default_factory=list, max_length=1_000)
    repeat_content_offsets: dict[str, int] = Field(default_factory=dict, max_length=1_000)
    questions_remaining: int = Field(
        0,
        ge=0,
        description=(
            "Remaining questions from the one authorized total budget. Zero is "
            "terminal and must remain zero while Memory continuation advances."
        ),
    )

    @model_validator(mode="after")
    def renewal_state_is_truthful(self) -> ReflectionContinuation:
        if self.renewal_required != (self.renewal_reason is not None):
            raise ValueError("reflection renewal reason must match renewal_required")
        if self.renewal_required and self.stages_remaining != 0:
            raise ValueError("renewal-required cursor cannot retain stage authority")
        return self


class LineageContinuation(BaseModel):
    """Bounded BFS state for another lineage operation.

    It is not read authority. The Bus fetches the caller's currently visible
    edge set again before applying this traversal state.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_fingerprint: str = Field(min_length=64, max_length=64)
    frontier_ids: list[str] = Field(min_length=1, max_length=1_000)
    visited_edge_ids: list[str] = Field(default_factory=list, max_length=10_000)
    visited_node_ids: list[str] = Field(default_factory=list, max_length=10_000)


class RecallQuery(BaseModel):
    """An input to ``MemoryBus.recall``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scope: MemoryScope
    query_text: str = Field(..., min_length=1)
    kinds: list[MemoryKind] = Field(
        default_factory=lambda: [MemoryKind.EPISODIC, MemoryKind.SEMANTIC, MemoryKind.REFLECTIVE]
    )
    time_window_start: datetime | None = None
    time_window_end: datetime | None = None
    tags_any: list[str] = Field(default_factory=list)
    tags_all: list[str] = Field(default_factory=list)
    entities_any: list[str] = Field(default_factory=list)
    # No `le`. It was 100 — a third authority for the recall result count,
    # disagreeing with both MAX_RECALL_FINAL_K (12) and recall_top_k3 (12). The
    # bound that matters is applied by the recall pipeline, which truncates and
    # audits; a smaller invented number in the wire shape only stopped a caller
    # asking. `ge=1` stays: asking for zero results is malformed, not modest.
    limit: int = Field(8, ge=1)
    rerank: bool = True
    continuation: RecallContinuation | None = None
    explain: bool = Field(
        False,
        description="If True, the response includes the per-signal score breakdown.",
    )


class ScoreBreakdown(BaseModel):
    relevance: float
    recency: float
    importance: float
    over_recall_penalty: float
    composite: float


class MemoryHit(BaseModel):
    """A single result returned by ``recall``."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    kind: MemoryKind
    content: str
    occurred_at: datetime
    importance: float
    confidence: float
    tags: list[str]
    provenance: dict[str, Any]
    epistemic_status: Literal["observed", "derived", "reflective"] = "observed"
    provenance_label: Literal[
        "direct_event", "consolidated_claim", "learned_procedure", "reflection"
    ] = "direct_event"
    authority_decision_id: str | None = None
    score: float
    score_breakdown: ScoreBreakdown | None = None
    # Phase 6.1.6: foundational cognitive category of the source row.
    # Populated by ``recall_by_category``; ``None`` for legacy / default
    # recall paths. Enables post-filter dispatch + introspection (operator
    # invariant #4 observability).
    cognitive_category: str | None = None


class Lineage(BaseModel):
    """The provenance trail of a memory: where it came from and what it became.

    Returned by ``MemoryBus.lineage``. Useful for debugging and for the memory
    inspector UI in the frontend (Phase 7).
    """

    model_config = ConfigDict(frozen=True)

    ref: MemoryRef
    sources: list[MemoryRef] = Field(default_factory=list)  # parents/inputs
    consolidated_into: list[MemoryRef] = Field(default_factory=list)
    reflected_into: list[MemoryRef] = Field(default_factory=list)
    superseded_by: MemoryRef | None = None
    audit_events: list[dict[str, Any]] = Field(default_factory=list)


class ReflectionScope(BaseModel):
    """Scope of a reflection cycle."""

    model_config = ConfigDict(frozen=True)

    scope: MemoryScope
    authority: MemoryWriteAuthority
    horizon_hours: int = Field(
        168,
        ge=1,
        description="Total look-back requested; one stage remains technically bounded.",
    )
    # No `le`. Twelve was a product opinion about how curious a reflection may
    # be, with no technical basis whatsoever.
    max_questions: int = Field(5, ge=1)
    continuation: ReflectionContinuation | None = None
    renewable: bool = False
    renew: bool = False


class ReflectionOutcome(str, Enum):
    NO_CANDIDATES = "no_candidates"
    PERSISTED = "persisted"
    QUESTION_BUDGET_EXHAUSTED = "question_budget_exhausted"
    GRANT_RENEWAL_REQUIRED = "grant_renewal_required"


class Reflection(BaseModel):
    """The output of a reflection cycle.

    A reflection is a higher-order memory. It is itself stored in the
    REFLECTIVE layer, citing the source memories it was derived from.
    """

    model_config = ConfigDict(frozen=True)

    id: UUID = Field(default_factory=uuid4)
    scope: MemoryScope
    questions: list[str]
    insights: list[str]
    source_ids: list[UUID]
    outcome: ReflectionOutcome
    persisted_refs: list[MemoryRef] = Field(default_factory=list)
    continuation: ReflectionContinuation | None = None
    question_budget_remaining: int = Field(0, ge=0)
    grant_stages_remaining: int = Field(0, ge=0)
    grant_renewal_required: bool = False
    memory_exhausted: bool = Field(
        True,
        description=(
            "True only when no source/content/horizon continuation remains. A zero "
            "question budget does not imply that the Memory horizon is exhausted."
        ),
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


# ----- Result envelopes ------------------------------------------------------


class RememberResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    ref: MemoryRef
    redaction_state: RedactionState
    pii_flags: list[str] = Field(default_factory=list)
    importance: float
    embedded: bool
    # Backward-compatible receipt field. Category-C forbids importance from
    # dropping an authorized durable write, so production MemoryBus receipts
    # always leave this False. Consumers still fail closed if an older or fake
    # implementation reports True.
    dropped: bool = False


class RecallResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    hits: list[MemoryHit]
    query: RecallQuery
    elapsed_ms: float
    seed: int | None = None
    explain_trace: dict[str, Any] | None = None
    continuation: RecallContinuation | None = None


# Status enum used by the consolidation pipeline; kept here so callers
# don't have to import internal modules.
ConsolidationKind = Literal[
    "consolidate_run",
    "consolidate_episodic",
    "consolidate_semantic",
    "reflection_cycle",
    "forgetting_sweep",
]


# ---------------------------------------------------------------------------
# Phase 6.1.2 ★ — cognitive-category foundational layer.
#
# The 8 cognitive categories are the human-compatible cognition framing
# locked in ADR 0008 (anti-collapse invariant). They are FOUNDATIONAL —
# every durable memory row carries one. The 9 engineering-kind overlays
# land in Phase 6.1.3 and NEVER replace these.
#
# Operator-locked at 2026-05-16: the 8-category set must remain first-
# class equal with the 9-kind engineering taxonomy. The set is
# mirrored in three places that the property tests in
# tests/cognitive/test_category_shapes.py keep in lockstep:
#
#   1. This enum.
#   2. ``app.db.cognitive_memory_models.COGNITIVE_CATEGORIES``.
#   3. ``alembic/versions/0023_memory_engine_expansion.py``
#      ``_COGNITIVE_CATEGORIES``.
# ---------------------------------------------------------------------------


class MemoryCategory(str, Enum):
    """The 8 foundational cognitive categories of human-compatible memory.

    Per ADR 0008 + ``docs/progress/COGNITIVE_OS_ALIGNMENT_2026-05-12.md``
    §6.1, these categories cover the breadth of human-compatible
    cognition. ``emotional_contextual`` is the GOVERNED layer: tightly
    bounded by operator policy §14 (4-value allow-list, mandatory TTL,
    no pinning, 7-day hard cap).
    """

    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"
    PROJECT = "project"
    PREFERENCE = "preference"
    TEMPORAL = "temporal"
    RELATIONAL = "relational"
    EMOTIONAL_CONTEXTUAL = "emotional_contextual"


# Anti-collapse invariant: the set MUST be exactly 8. Any future
# expansion or contraction is a doctrinal change requiring a
# superseding ADR (currently ADR 0002 + ADR 0008).
assert len(MemoryCategory) == 8, (
    "MemoryCategory must have exactly 8 members (ADR 0008 anti-collapse "
    f"invariant). Got: {len(MemoryCategory)}"
)


# ---------------------------------------------------------------------------
# Phase 6.1.3 ★ — engineering-kind overlay layer.
#
# The 9 engineering kinds are OPTIONAL OVERLAYS that compose on top of
# the 8 foundational cognitive categories from MemoryCategory above.
# Per ADR 0008 + design doc §5, engineering kinds NEVER replace
# cognitive categories — every memory row carries a foundational
# ``cognitive_category``, and rows may ADDITIONALLY carry an
# ``engineering_kind``.
#
# Anti-collapse + disjointness invariants enforced at module-load time
# and by property tests in tests/cognitive/test_engineering_payloads.py:
#
#   1. ``len(EngineeringMemoryKind) == 9`` (exact membership lock).
#   2. ``set(MemoryCategory.values) & set(EngineeringMemoryKind.values) == ∅``
#      (engineering namespace is disjoint from cognitive namespace).
#   3. Three-way lockstep with the ORM
#      (``app.db.cognitive_memory_models.ENGINEERING_KINDS``) and the
#      migration 0023 ``_ENGINEERING_KINDS`` tuple.
# ---------------------------------------------------------------------------


class EngineeringMemoryKind(str, Enum):
    """The 9 optional engineering-kind overlays per ADR 0008.

    Each kind has a structured payload in
    :mod:`app.memory.engineering_payloads`. Production FailureMemory
    logic is reserved (per doctrine §16.5 + design doc §9) — the
    ``FAILURE`` kind ships its shape only; no production code writes
    to ``failure_signature_stub`` until Tier-2 lands.
    """

    REPOSITORY = "repository"
    OPERATIONAL = "operational"
    FAILURE = "failure"
    REASONING_LINEAGE = "reasoning_lineage"
    ARCHITECTURAL_DECISION = "architectural_decision"
    DEPLOYMENT = "deployment"
    CAUSAL_EVENT = "causal_event"
    HUMAN_PREFERENCE = "human_preference"
    CONSTRAINT_HISTORY = "constraint_history"


# Anti-collapse invariant #1: exactly 9 members.
assert len(EngineeringMemoryKind) == 9, (
    "EngineeringMemoryKind must have exactly 9 members (ADR 0008 + "
    f"design doc §5). Got: {len(EngineeringMemoryKind)}"
)

# Anti-collapse invariant #2: engineering namespace disjoint from
# cognitive namespace. Enforced at import time so a typo collision
# blocks the process from starting.
_cognitive_values = frozenset(m.value for m in MemoryCategory)
_engineering_values = frozenset(m.value for m in EngineeringMemoryKind)
assert _cognitive_values.isdisjoint(_engineering_values), (
    "MemoryCategory and EngineeringMemoryKind value sets must be disjoint "
    f"(ADR 0008 anti-collapse). Overlap: {_cognitive_values & _engineering_values}"
)
del _cognitive_values, _engineering_values

# ---------------------------------------------------------------------------
# Phase 6.1.4 — lineage edges + explain_action types.
#
# Mirrored against the 7-value CHECK constraint on memory_lineage_edge
# (migration 0023) and ``app.db.cognitive_memory_models.CONSUMPTION_KINDS``.
# The property test in tests/cognitive/test_memory_lineage.py keeps the
# three copies in lockstep.
# ---------------------------------------------------------------------------


ConsumptionKind = Literal[
    "recalled",
    "consolidated_from",
    "reflected_from",
    "cited_in_response",
    "used_in_plan_step",
    "fed_to_constraint_check",
    "supplied_artifact",
]
"""The 7 consumption-edge kinds (operator-locked at migration 0023)."""


LineageDirection = Literal["forward", "backward"]
"""Direction of lineage walk.

* ``forward``  — given a source memory, walk to memories that consumed it.
* ``backward`` — given a consumer memory, walk to its source memories.
"""


class LineageEdgeRef(BaseModel):
    """A handle to a single ``memory_lineage_edge`` row.

    Carries enough metadata that callers can introspect WHY a memory
    appears in a walk result (the operator caution 2026-05-16 on
    observability + introspection — operator invariant #4).
    """

    model_config = ConfigDict(frozen=True)

    id: str
    consumer_id: str
    source_id: str
    tenant_id: str
    consumption_kind: ConsumptionKind
    agent_id: str | None = None
    run_id: str | None = None
    recorded_at: datetime


class ScoreContribution(BaseModel):
    """Per-source contribution breakdown returned by ``explain_action``.

    The score breakdown mirrors :class:`ScoreBreakdown` (recall pipeline)
    but is computed retrospectively for a single edge — there is no
    ``recall`` query at the time ``explain_action`` runs, so the
    components are derived from the stored memory's intrinsic
    properties (importance / recency / access count) instead.
    """

    model_config = ConfigDict(frozen=True)

    source_ref: MemoryRef
    consumption_kind: ConsumptionKind
    importance: float
    recency_factor: float = Field(..., ge=0.0, le=1.0)
    access_count: int = Field(..., ge=0)
    composite: float
    recorded_at: datetime


class ActionExplanation(BaseModel):
    """Structured response from ``MemoryBus.explain_action``.

    Each contribution carries (a) the source memory ref, (b) the
    consumption kind by which it was linked, and (c) a composite score
    breakdown so the recipient can understand *why* a memory entered
    the lineage trail. Phase 7.M memory inspector consumes this shape.
    """

    model_config = ConfigDict(frozen=True)

    action_ref: MemoryRef
    contributions: list[ScoreContribution] = Field(default_factory=list)
    walked_at: datetime
    bounded_by_max_depth: bool = Field(
        False,
        description=(
            "True when the backward walk hit MAX_LINEAGE_DEPTH and "
            "returned a truncated trail — caller should treat the "
            "contributions list as a partial view."
        ),
    )
    continuation: LineageContinuation | None = Field(
        None,
        description="Scope-revalidated cursor for the next bounded lineage page.",
    )


# ---------------------------------------------------------------------------
# Phase 6.1.5 — multimodal artifact association types.
#
# Mirrored against the 7-value CHECK constraint on memory_artifact
# (migration 0023) and ``app.db.cognitive_memory_models.ARTIFACT_KINDS``.
# The property test in tests/cognitive/test_memory_artifacts.py keeps the
# three copies in lockstep.
# ---------------------------------------------------------------------------


ArtifactKind = Literal[
    "text",
    "document",
    "audio",
    "image",
    "video",
    "code",
    "structured",
]
"""The 7 multimodal artifact kinds (operator-locked at migration 0023)."""


class ArtifactSpec(BaseModel):
    """Input shape for ``MemoryBus.attach_artifact``.

    Author-facing payload that carries the artifact metadata. The
    ``storage_ref`` is OPAQUE TO THE BUS — it's a MinIO path, URL, or
    inline-structured-payload pointer the caller has already
    materialized externally. Phase 6.1.5 stores the reference only;
    the actual upload is a separate concern outside this commit's
    scope (matches the doctrine of "separation of storage substrate
    from upload mechanism"; a future capability commit can ship a
    MinIO upload helper).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_kind: ArtifactKind
    storage_ref: str = Field(
        ...,
        min_length=1,
        max_length=1024,
        description="Opaque pointer (MinIO path / URL / inline payload).",
    )
    mime_type: str | None = Field(None, max_length=128)
    size_bytes: int | None = Field(None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArtifactRef(BaseModel):
    """Handle returned by ``MemoryBus.attach_artifact``.

    Carries the full materialized record (id + memory_id + tenant_id +
    kind + storage_ref + mime + size + metadata + created_at) so
    callers can introspect what was actually persisted. Phase 7.M
    memory inspector consumes this shape.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    memory_id: str
    tenant_id: str
    artifact_kind: ArtifactKind
    storage_ref: str
    mime_type: str | None = None
    size_bytes: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class MemoryHitWithArtifacts(BaseModel):
    """A recall hit enriched with its attached artifacts.

    Returned by ``MemoryBus.recall_with_artifacts``. The hit is the
    standard recall result; the artifacts list is filtered by the
    same tenant scope as the hit (OWASP A01 defence — the fetch
    query JOINs on ``tenant_id``).
    """

    model_config = ConfigDict(frozen=True)

    hit: MemoryHit
    artifacts: list[ArtifactRef] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Phase 6.1.6 — recall introspection + explanation types.
#
# ``RecallExplanation`` is the structured response from
# ``MemoryBus.explain_recall(query, hit_id)``. Phase 7.M memory inspector
# consumes this shape. Operator invariant #4 — engineers must be able to
# ask "why was this recalled?" with a queryable answer.
# ---------------------------------------------------------------------------


class RecallExplanation(BaseModel):
    """Structured per-hit recall explanation.

    Carries the composite-score breakdown (relevance / recency /
    importance / over-recall penalty / composite), the filter trail
    that survived metadata pruning, and the dedup decision. The
    walk path is bounded: ``explain_recall`` re-runs ``recall`` for
    the given query, locates the hit, and packages the breakdown.
    """

    model_config = ConfigDict(frozen=True)

    hit_id: UUID
    query: RecallQuery
    score_breakdown: ScoreBreakdown
    filter_trail: list[str] = Field(
        default_factory=list,
        description=(
            "Human-readable filter steps the hit survived, e.g. "
            "['category=preference', 'tags_any=urgent', 'tenant=tenant_a']."
        ),
    )
    dedup_decision: Literal["kept", "deduped"] = "kept"
    walked_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
    )


# ---------------------------------------------------------------------------
# Phase 6.1.8 — compaction + decay-log types.
#
# Per design doc §10 + operator invariant #4 (observability):
# CompactionResult is the structured return of MemoryBus.compact_memories
# and DecayEvent is the unified timeline event returned by
# MemoryBus.decay_log. Phase 7.M memory inspector consumes both shapes.
# ---------------------------------------------------------------------------


class CompactionResult(BaseModel):
    """Summary of one compaction-job run.

    ``rows_compacted`` and ``rows_forgotten`` remain zero until an explicitly
    authorized, provenance-preserving consolidation contract exists. Candidate
    analysis alone is not lifecycle authority. ``high_signal_preserved`` is
    the operator continuous-validation surface.
    """

    model_config = ConfigDict(frozen=True)

    job_run_id: str
    tenant_id: str
    started_at: datetime
    completed_at: datetime
    rows_examined: int = Field(..., ge=0)
    rows_compacted: int = Field(0, ge=0)
    rows_forgotten: int = Field(..., ge=0)
    high_signal_preserved: int = Field(..., ge=0)
    dry_run: bool = False


class DecayEvent(BaseModel):
    """A single event in the decay timeline returned by ``decay_log``.

    Covers both compaction-job audit rows + manual forget audit rows.
    The bus method composes the two sources into a unified ordered
    timeline.
    """

    model_config = ConfigDict(frozen=True)

    event_kind: Literal[
        "compaction_completed",
        "compaction_rejected",
        "manual_forget",
    ]
    tenant_id: str
    occurred_at: datetime
    rows_examined: int = 0
    rows_forgotten: int = 0
    high_signal_preserved: int = 0
    details: dict[str, Any] = Field(default_factory=dict)
