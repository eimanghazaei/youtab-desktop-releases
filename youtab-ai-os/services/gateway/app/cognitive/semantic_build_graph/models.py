"""Semantic build-graph shapes — Amendment §D.

The graph spans **14 NodeKind values** and **13 EdgeKind values**
covering code symbols, modules, packages, deployment units,
infrastructure components, schema tables + migrations, service
endpoints, agent roles, tools, CI pipeline steps, test targets,
runtime services, and configuration artifacts — far beyond static
import graphs. This breadth is what makes "if this changes, what
actually breaks?" a tractable query at the semantic level rather than
just at the syntactic level.

Anti-shrink invariant: removing any field of :class:`BlastRadius`,
:class:`WhatBreaksReport`, or :class:`RollbackChain` requires a
ROADMAP scope-reduction row.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ===========================================================================
# Node kinds — what entities the graph tracks.
# ===========================================================================


NodeKind = Literal[
    "code_symbol",
    "code_module",
    "code_package",
    "deployment_unit",
    "infrastructure_component",
    "schema_table",
    "schema_migration",
    "service_endpoint",
    "agent_role",
    "tool",
    "ci_pipeline_step",
    "test_target",
    "runtime_service",
    "configuration_artifact",
]
"""14 node kinds. Open enum — new kinds add as values, not new types."""


# ===========================================================================
# Edge kinds — what relationships the graph tracks.
# ===========================================================================


EdgeKind = Literal[
    "imports",
    "calls",
    "runtime_depends_on",
    "deploys_alongside",
    "schema_modifies",
    "schema_referenced_by",
    "service_calls",
    "agent_invokes_tool",
    "ci_runs",
    "test_covers",
    "owns",
    "configures",
    "supersedes",
]
"""13 edge kinds spanning code + runtime + deployment + schema +
service-to-service + CI + ownership."""


# ===========================================================================
# Graph primitives.
# ===========================================================================


class SemanticNode(BaseModel):
    """One node in the semantic build graph."""

    model_config = ConfigDict(frozen=True)

    node_id: str = Field(..., min_length=1, max_length=128)
    kind: NodeKind
    name: str = Field(..., min_length=1, max_length=256)
    project_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)

    source_ref: str | None = Field(default=None, max_length=512)
    """e.g. for ``code_symbol`` a symbol_id; for ``schema_table`` a
    fully-qualified table name; for ``service_endpoint`` a URL pattern."""

    metadata: dict[str, Any] = Field(default_factory=dict)


class SemanticNodeRef(BaseModel):
    """Lightweight reference used by edges + queries."""

    model_config = ConfigDict(frozen=True)

    node_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)


EdgeDeclaration = Literal[
    "declared",
    "inferred_static",
    "inferred_runtime",
]


class SemanticEdge(BaseModel):
    """One directed edge in the graph.

    ``declared_or_inferred`` distinguishes edges captured explicitly
    by the producer (e.g. an import statement) from edges inferred by
    a static analyser (call graph) or by runtime observation
    (distributed-trace correlation)."""

    model_config = ConfigDict(frozen=True)

    from_node: SemanticNodeRef
    to_node: SemanticNodeRef
    kind: EdgeKind
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence_refs: tuple[str, ...] = Field(default=())
    declared_or_inferred: EdgeDeclaration = "declared"


# ===========================================================================
# Change references (graph-level — distinct from cognitive.code's
# CodeChangeRef which is code-only).
# ===========================================================================


class SemanticChangeRef(BaseModel):
    """Reference to a change set the graph reasoner consults.

    Wider than :class:`app.cognitive.code.CodeChangeRef` because the
    semantic graph spans more than code (deployments, schemas,
    infrastructure). A change can affect nodes of multiple kinds.
    """

    model_config = ConfigDict(frozen=True)

    change_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    diff_hash: str | None = Field(default=None, max_length=128)
    affected_nodes: tuple[SemanticNodeRef, ...] = Field(default=())
    introduced_at: datetime | None = None


# ===========================================================================
# BlastRadius — multi-domain impact (NodeKind-spanning).
# ===========================================================================


class BlastRadius(BaseModel):
    """Approximate downstream impact of a change.

    Distinct from :class:`app.cognitive.code.BlastRadius` (which is
    code-symbol-only). This one spans every node kind the graph
    tracks: code, deployments, schemas, services, CI, tests.

    Anti-shrink invariant per Amendment §D: every field below is
    required surface. Removing any requires a ROADMAP scope-reduction
    row.
    """

    model_config = ConfigDict(frozen=True)

    change_ref: SemanticChangeRef
    direct: tuple[SemanticNodeRef, ...] = Field(default=())
    """Nodes the change touches first-degree."""
    transitive: tuple[SemanticNodeRef, ...] = Field(default=())
    """Nodes reachable from ``direct`` through edges."""
    ci_targets: tuple[SemanticNodeRef, ...] = Field(default=())
    """test_target / ci_pipeline_step nodes that would re-run."""
    deployment_impacts: tuple[SemanticNodeRef, ...] = Field(default=())
    """deployment_unit / runtime_service nodes the change touches."""
    schema_impacts: tuple[SemanticNodeRef, ...] = Field(default=())
    """schema_table / schema_migration nodes affected."""
    service_impacts: tuple[SemanticNodeRef, ...] = Field(default=())
    """service_endpoint nodes whose contract may move."""

    max_depth_reached: int = Field(default=0, ge=0)
    """How many hops the traversal explored. If a hard depth bound
    was hit, ``confidence_per_finding`` should reflect that."""

    confidence_per_finding: dict[str, float] = Field(default_factory=dict)
    """Map of ``node_id`` → confidence in [0.0, 1.0]."""


# ===========================================================================
# WhatBreaksReport — graded answer to the core query.
# ===========================================================================


class WhatBreaksReport(BaseModel):
    """The answer to *"if this changes, what actually breaks?"*

    Graded into three confidence buckets so consumers (the approval
    workflow, the planner, Project Edit Mode diff review) can decide
    what to gate on. ``would_break`` triggers hard gates;
    ``probably_breaks`` triggers human review; ``possibly_affects``
    surfaces in the diff context without gating.

    Anti-shrink invariant per Amendment §D: every gradation + the
    rationale map are required surface.
    """

    model_config = ConfigDict(frozen=True)

    change_ref: SemanticChangeRef

    would_break: tuple[SemanticNodeRef, ...] = Field(default=())
    """High-confidence breakage. Approval-workflow hard gate."""

    probably_breaks: tuple[SemanticNodeRef, ...] = Field(default=())
    """Moderate-confidence breakage. Human review recommended."""

    possibly_affects: tuple[SemanticNodeRef, ...] = Field(default=())
    """Low-confidence ripple. Surfaced in diff context, not gated."""

    confidence_per_finding: dict[str, float] = Field(default_factory=dict)
    rationale_per_finding: dict[str, str] = Field(default_factory=dict)
    """Per-node-id structured explanation. Phase 7.K approval-queue UI
    consumes this to surface the *why* alongside the *what*."""


# ===========================================================================
# RollbackChain — per-step reversibility.
# ===========================================================================


class RollbackStep(BaseModel):
    """One step in a multi-step rollback plan."""

    model_config = ConfigDict(frozen=True)

    step_id: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., max_length=1024)
    target_node: SemanticNodeRef
    reversible: bool = True
    estimated_blast_radius_size: int = Field(default=0, ge=0)
    """Approximate count of nodes affected by this step alone."""
    dependencies_on_steps: tuple[str, ...] = Field(default=())
    """Step IDs that must complete first."""


class RollbackChain(BaseModel):
    """Auditable rollback plan computed from the graph.

    Anti-shrink invariant per Amendment §D: ``reversibility_per_step``
    + ``dependencies_per_step`` + ``estimated_blast_radius_per_step``
    cannot be removed — they are the load-bearing fields the approval
    workflow + autonomous-coding workflows consult.
    """

    model_config = ConfigDict(frozen=True)

    change_ref: SemanticChangeRef
    steps: tuple[RollbackStep, ...] = Field(default=())
    reversibility_per_step: dict[str, bool] = Field(default_factory=dict)
    dependencies_per_step: dict[str, tuple[str, ...]] = Field(
        default_factory=dict
    )
    estimated_blast_radius_per_step: dict[str, int] = Field(
        default_factory=dict
    )


__all__ = [
    "BlastRadius",
    "EdgeDeclaration",
    "EdgeKind",
    "NodeKind",
    "RollbackChain",
    "RollbackStep",
    "SemanticChangeRef",
    "SemanticEdge",
    "SemanticNode",
    "SemanticNodeRef",
    "WhatBreaksReport",
]
