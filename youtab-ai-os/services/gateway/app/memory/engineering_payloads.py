"""Phase 6.1 Commit 6.1.3 ★ — per-engineering-kind Pydantic payloads
(overlay layer).

These are the 9 author-facing payload shapes for the 9 engineering-
kind overlays defined in :class:`app.memory.types.EngineeringMemoryKind`.
Engineering kinds compose ON TOP of the 8 foundational cognitive
categories (see :class:`app.memory.types.MemoryCategory` +
:mod:`app.memory.category_shapes`); they do NOT replace them.

| Engineering kind | Payload shape | High-signal preservation? |
|---|---|---|
| ``repository`` | :class:`RepositoryMemoryPayload` | no |
| ``operational`` | :class:`OperationalMemoryPayload` | conditional (severity in {error, critical}) |
| ``failure`` | :class:`FailureMemoryPayload` | RESERVED — no production writes |
| ``reasoning_lineage`` | :class:`ReasoningLineagePayload` | no |
| ``architectural_decision`` | :class:`ArchitecturalDecisionPayload` | **yes** (continuity-critical) |
| ``deployment`` | :class:`DeploymentMemoryPayload` | no |
| ``causal_event`` | :class:`CausalEventMemoryPayload` | no |
| ``human_preference`` | :class:`HumanPreferenceMemoryPayload` | **yes** (continuity-critical) |
| ``constraint_history`` | :class:`ConstraintHistoryPayload` | **yes** (continuity-critical) |

**Anti-collapse invariant** (ADR 0008): every engineering payload is
written together with its parent memory's foundational
``cognitive_category``. The bus layer (lands in Phase 6.1.4+) is
responsible for stamping the cognitive_category onto the
``memory_engineering`` row at write time. This module ships shapes
only — no DB writes from 6.1.3.

**High-signal preservation** (operator caution 2026-05-16): the
:data:`FORCE_PERSIST_KINDS` constant enumerates the three engineering
kinds the bus auto-flips to ``force_persist=True`` so they survive
compaction and bypass the importance-write threshold:

* ``architectural_decision`` — ADR-class signals, continuity-critical.
* ``constraint_history`` — constraint-envelope evolution, audit-load-bearing.
* ``human_preference`` — engineering-domain user preferences, durable
  across long interaction droughts.

**Reserved Tier-2 discipline** (doctrine §16.5 + design doc §9):
:class:`FailureMemoryPayload` ships as a SHAPE ONLY. No Phase 6.1
code path writes a row carrying this payload to the database. The
``failure_signature_stub`` / ``recovery_strategy_stub`` /
``regression_signature_stub`` tables exist as schema foundations
only; the property test in Phase 6.1.7 will assert zero writes.

**Pydantic discipline**: every payload uses
``ConfigDict(frozen=True, extra="forbid")`` — payloads are immutable
once instantiated and reject unknown fields so a typo cannot sneak a
prohibited-field through (mirrors the
:mod:`app.memory.category_shapes` discipline lock).
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.memory.types import EngineeringMemoryKind


# ---------------------------------------------------------------------------
# High-signal preservation tagging.
#
# The bus layer (Phase 6.1.4+) consults this set to auto-flip
# force_persist=True on memory_engineering rows whose engineering_kind
# is continuity-critical. 6.1.3 ships the constant only; no DB writes.
# ---------------------------------------------------------------------------


FORCE_PERSIST_KINDS: frozenset[str] = frozenset(
    {
        "architectural_decision",
        "constraint_history",
        "human_preference",
    }
)
"""Engineering kinds the bus auto-flips ``force_persist=True`` for.

Per operator caution 2026-05-16: these three engineering kinds are
continuity-critical — they MUST survive the importance-threshold drop
at write time and the compaction sweep. Belt-and-braces with the DB
column-default discipline in
:class:`app.db.cognitive_memory_models.MemoryEngineering` (which
defaults ``force_persist=FALSE`` at the column level; the bus flips
it to TRUE before insert when the kind appears here).

Property test in ``tests/cognitive/test_engineering_payloads.py``
asserts every member of this set is also a member of
:class:`app.memory.types.EngineeringMemoryKind`.
"""


# ---------------------------------------------------------------------------
# 1. Repository payload — code-context links.
# ---------------------------------------------------------------------------


class RepositoryMemoryPayload(BaseModel):
    """Repository-context overlay (code/file/line/symbol pointers).

    Composes with cognitive categories ``semantic`` (knowledge about
    the code) and ``procedural`` (how the code does things).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo_id: str = Field(..., min_length=1, max_length=128)
    commit_sha: str | None = Field(None, max_length=64)
    file_path: str | None = Field(None, max_length=1024)
    line_range: tuple[int, int] | None = Field(
        None,
        description="(start_line, end_line) — inclusive; both 1-indexed.",
    )
    symbol_id: str | None = Field(
        None,
        max_length=255,
        description="Links to ``cognitive/code/Symbol`` when known.",
    )


# ---------------------------------------------------------------------------
# 2. Operational payload — incidents, deploys, alerts.
# ---------------------------------------------------------------------------


class OperationalMemoryPayload(BaseModel):
    """Operational-event overlay (incidents / outages / alerts /
    deploys / rollbacks / scheduled maintenance).

    Severity drives high-signal preservation at the bus layer: rows
    with ``severity in {error, critical}`` get ``force_persist=True``
    even when this engineering kind is not in
    :data:`FORCE_PERSIST_KINDS`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_kind: Literal[
        "incident",
        "outage",
        "alert_fired",
        "deploy_complete",
        "rollback",
        "scheduled_maintenance",
    ]
    service_name: str | None = Field(None, max_length=128)
    started_at: datetime
    ended_at: datetime | None = None
    severity: Literal["info", "warning", "error", "critical"] | None = None


# ---------------------------------------------------------------------------
# 3. Failure payload — RESERVED Tier-2 (no production writes).
# ---------------------------------------------------------------------------


class FailureMemoryPayload(BaseModel):
    """Failure-event overlay shape — **RESERVED Tier-2; SHAPE ONLY**.

    Per doctrine §16.5 + design doc §9 + Phase 6.1.7 property test:
    **NO Phase 6.1 code path writes a memory_engineering row carrying
    this payload to the database.** The shape exists so downstream
    Tier-2 / Tier-3 phases can pick it up without further design
    iteration.

    The associated stub tables (``failure_signature_stub`` /
    ``recovery_strategy_stub`` / ``regression_signature_stub`` in
    migration 0023) exist as schema foundations only. Their first
    production writer is reserved for the Tier-2 FailureMemory phase
    that lands after Phase 6.1 closes — not before.

    If you find yourself wanting to write through this payload in
    Phase 6.1 code, STOP and surface the request as a doctrine review.
    Premature activation is the failure mode this comment guards
    against.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    failure_kind: Literal[
        "bug",
        "regression",
        "flaky_test",
        "deployment_failure",
        "rollback_required",
        "security_incident",
    ]
    affected_artifacts: tuple[str, ...] = ()
    resolved_at: datetime | None = None
    resolution_summary: str | None = None


# ---------------------------------------------------------------------------
# 4. Reasoning-lineage payload — memory-scoped reasoning records.
# ---------------------------------------------------------------------------


class ReasoningLineagePayload(BaseModel):
    """Lighter-weight reasoning-trail wrapper.

    Distinct from the first-class lineage edges in
    ``memory_lineage_edge`` (Phase 6.1.4): this payload is for
    memory-scoped reasoning records that travel with the
    memory_engineering row, not the inter-memory edge graph.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    consumed_memory_ids: tuple[str, ...] = Field(..., min_length=1)
    produced_action_kind: str = Field(..., min_length=1, max_length=128)
    agent_id: str | None = Field(None, max_length=64)
    run_id: str | None = Field(None, max_length=64)


# ---------------------------------------------------------------------------
# 5. Architectural-decision payload — HIGH-SIGNAL PRESERVATION.
# ---------------------------------------------------------------------------


class ArchitecturalDecisionPayload(BaseModel):
    """ADR-class overlay — continuity-critical.

    Bus layer auto-flips ``force_persist=True`` for this kind (see
    :data:`FORCE_PERSIST_KINDS`). Architectural decisions survive the
    importance-threshold drop and the compaction sweep.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    adr_ref: str | None = Field(
        None,
        max_length=128,
        description="Link to ADR 0001..XXXX when applicable.",
    )
    decision_summary: str = Field(..., min_length=1)
    superseded_by: str | None = Field(None, max_length=128)
    rationale: str | None = None


# ---------------------------------------------------------------------------
# 6. Deployment payload — deploy lifecycle records.
# ---------------------------------------------------------------------------


class DeploymentMemoryPayload(BaseModel):
    """Deployment-event overlay."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    deploy_id: str = Field(..., min_length=1, max_length=128)
    environment: Literal[
        "production",
        "staging",
        "canary",
        "preview",
        "dev",
    ]
    deployed_at: datetime
    deployed_by_user_id: str | None = Field(None, max_length=64)
    outcome: (
        Literal[
            "success",
            "rolled_back",
            "failed",
            "in_flight",
        ]
        | None
    ) = None
    artifacts_deployed: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# 7. Causal-event payload — directed cause/effect relations.
# ---------------------------------------------------------------------------


class CausalEventMemoryPayload(BaseModel):
    """Directed cause/effect overlay.

    Distinct from :class:`app.memory.category_shapes.RelationalMemoryShape`
    (which captures subject-predicate-object knowledge-graph evolution):
    this overlay captures *event-level* causality with confidence
    scoring and evidence pointers.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cause_event_id: str = Field(..., min_length=1, max_length=64)
    effect_event_id: str = Field(..., min_length=1, max_length=64)
    relation: Literal[
        "caused",
        "enabled",
        "blocked",
        "triggered",
        "preceded",
    ]
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence_refs: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# 8. Human-preference payload — HIGH-SIGNAL PRESERVATION.
#
# Distinct from cognitive category "preference" (general user
# preferences via PreferenceMemoryShape): this is engineering-domain
# preference — code style, review thoroughness, rollback aggressiveness,
# etc. Per design doc §23.2 Q5 operator confirmation: BOTH exist
# intentionally; the cognitive category covers ANY user preference,
# the engineering kind covers engineering-domain specifics.
# ---------------------------------------------------------------------------


class HumanPreferenceMemoryPayload(BaseModel):
    """Engineering-domain user preference overlay — continuity-critical.

    Bus layer auto-flips ``force_persist=True`` for this kind (see
    :data:`FORCE_PERSIST_KINDS`). Engineering-domain preferences (code
    style, review thoroughness, rollback aggressiveness, formatting,
    linting strictness) survive compaction.

    **Distinction from cognitive ``preference``**: per design doc
    §23.2 Q5 operator confirmation, the cognitive category
    ``preference`` covers ANY user preference; this engineering kind
    covers engineering-DOMAIN preferences specifically. The
    distinction is operator-locked.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    user_id: str = Field(..., min_length=1, max_length=64)
    engineering_axis: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description=(
            "e.g. 'code_style', 'review_thoroughness', "
            "'rollback_aggressiveness', 'auto_format_on_save'."
        ),
    )
    value: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    observed_at: datetime


# ---------------------------------------------------------------------------
# 9. Constraint-history payload — HIGH-SIGNAL PRESERVATION.
# ---------------------------------------------------------------------------


class ConstraintHistoryPayload(BaseModel):
    """Constraint-envelope change history — continuity-critical.

    Bus layer auto-flips ``force_persist=True`` for this kind (see
    :data:`FORCE_PERSIST_KINDS`). Phase 6.7 approval workflow consumes
    this time-series.

    **Decoupling note (operator Q4 confirmation)**: ``constraint_kind``
    stays a plain ``str`` in this isolated-review commit. A future
    capability commit may tighten the type by importing the
    ``ConstraintKind`` enum from
    :mod:`app.cognitive.constraint_aware_execution` — but that
    coupling is deliberately deferred to keep 6.1.3 review-isolated.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    constraint_kind: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description=(
            "Plain str by design (operator Q4 2026-05-16) — future "
            "capability commit may tighten to "
            "``cognitive.constraint_aware_execution.ConstraintKind``."
        ),
    )
    old_value: str | None = None
    new_value: str = Field(..., min_length=1)
    changed_at: datetime
    changed_by_user_id: str | None = Field(None, max_length=64)
    source: Literal[
        "tenant_policy",
        "role_policy",
        "intent_registry",
        "operator_override",
        "autonomous_workflow_declared",
    ]


# ---------------------------------------------------------------------------
# Per-kind payload registry — single source of truth for "which
# payload shape belongs to which engineering kind".
#
# The bus layer (Phase 6.1.4+) uses this registry to dispatch
# payload validation at write time. The property test in
# tests/cognitive/test_engineering_payloads.py asserts every
# EngineeringMemoryKind value has a registered payload.
# ---------------------------------------------------------------------------


PAYLOAD_FOR_KIND: dict[EngineeringMemoryKind, type[BaseModel]] = {
    EngineeringMemoryKind.REPOSITORY: RepositoryMemoryPayload,
    EngineeringMemoryKind.OPERATIONAL: OperationalMemoryPayload,
    EngineeringMemoryKind.FAILURE: FailureMemoryPayload,
    EngineeringMemoryKind.REASONING_LINEAGE: ReasoningLineagePayload,
    EngineeringMemoryKind.ARCHITECTURAL_DECISION: ArchitecturalDecisionPayload,
    EngineeringMemoryKind.DEPLOYMENT: DeploymentMemoryPayload,
    EngineeringMemoryKind.CAUSAL_EVENT: CausalEventMemoryPayload,
    EngineeringMemoryKind.HUMAN_PREFERENCE: HumanPreferenceMemoryPayload,
    EngineeringMemoryKind.CONSTRAINT_HISTORY: ConstraintHistoryPayload,
}


__all__ = [
    "ArchitecturalDecisionPayload",
    "CausalEventMemoryPayload",
    "ConstraintHistoryPayload",
    "DeploymentMemoryPayload",
    "FORCE_PERSIST_KINDS",
    "FailureMemoryPayload",
    "HumanPreferenceMemoryPayload",
    "OperationalMemoryPayload",
    "PAYLOAD_FOR_KIND",
    "ReasoningLineagePayload",
    "RepositoryMemoryPayload",
]
