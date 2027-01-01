"""SemanticBuildGraphReader + SemanticBuildGraphWriter protocols +
their no-op defaults.

Per Amendment §D, the load-bearing query surface is the four
"what-breaks" methods on :class:`SemanticBuildGraphReader`:

* :meth:`blast_radius_of`
* :meth:`ci_test_blast_radius`
* :meth:`rollback_dependency_chain`
* :meth:`query_what_breaks_if`

These cannot be removed or narrowed without a ROADMAP scope-reduction
row. The anti-shrink test in
``tests/cognitive/test_semantic_build_graph.py`` asserts the
methods + their shapes.

Phase 6.0.6 defaults raise :class:`NotImplementedYet` with
``phase="7.6"`` (Project Edit Mode + Phase 6.7 approval workflow wire
the production graph implementation).
"""
from __future__ import annotations

from typing import Protocol

from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.semantic_build_graph.models import (
    BlastRadius,
    EdgeKind,
    NodeKind,
    RollbackChain,
    SemanticChangeRef,
    SemanticEdge,
    SemanticNode,
    SemanticNodeRef,
    WhatBreaksReport,
)


# ===========================================================================
# Reader — 7 methods including the 4 load-bearing "what-breaks" queries.
# ===========================================================================


class SemanticBuildGraphReader(Protocol):
    """Read side of the semantic build graph.

    The four "what-breaks" methods at the bottom of this surface are
    the load-bearing direction lock per Amendment §D. They answer the
    core question *"if this changes, what actually breaks?"* at the
    semantic level — across code, deployments, schemas, services, CI,
    and runtime-dependency boundaries.
    """

    def nodes_of_kind(
        self,
        project_id: str,
        kind: NodeKind,
        scope: TenantScope,
    ) -> list[SemanticNode]: ...

    def edges_from(
        self,
        node: SemanticNodeRef,
        edge_kinds: tuple[EdgeKind, ...] | None,
        scope: TenantScope,
    ) -> list[SemanticEdge]: ...

    def edges_to(
        self,
        node: SemanticNodeRef,
        edge_kinds: tuple[EdgeKind, ...] | None,
        scope: TenantScope,
    ) -> list[SemanticEdge]: ...

    # ---- Load-bearing "what-breaks" queries (anti-shrink) -------------

    def blast_radius_of(
        self, change: SemanticChangeRef, scope: TenantScope
    ) -> BlastRadius:
        """Multi-domain blast radius. Returns code + deployment +
        schema + service impacts."""
        ...

    def ci_test_blast_radius(
        self, change: SemanticChangeRef, scope: TenantScope
    ) -> list[SemanticNodeRef]:
        """Subset of ``blast_radius_of`` — the CI / test targets that
        would re-run. Phase 6.8 cost-aware router consumes this to
        estimate cost-of-change."""
        ...

    def rollback_dependency_chain(
        self, change: SemanticChangeRef, scope: TenantScope
    ) -> RollbackChain:
        """Auditable rollback plan with per-step reversibility +
        dependencies + estimated blast radius."""
        ...

    def query_what_breaks_if(
        self, change: SemanticChangeRef, scope: TenantScope
    ) -> WhatBreaksReport:
        """The graded answer to the core question. Three confidence
        buckets so consumers (approval workflow, planner, Project
        Edit Mode) can decide what to gate on."""
        ...


# ===========================================================================
# Writer — 3 methods.
# ===========================================================================


class SemanticBuildGraphWriter(Protocol):
    """Write side of the graph. Phase 6.0.6 ships the protocol only;
    Phase 7.6 + Phase 6.7 wire production implementations that register
    nodes from the code indexer, the deployment pipeline, schema
    migrations, etc."""

    def register_node(
        self, node: SemanticNode, scope: TenantScope
    ) -> None: ...

    def register_edge(
        self, edge: SemanticEdge, scope: TenantScope
    ) -> None: ...

    def invalidate(
        self, node_ref: SemanticNodeRef, scope: TenantScope
    ) -> None: ...


# ===========================================================================
# Defaults — skeleton-only, all methods raise NotImplementedYet(phase="7.6").
# ===========================================================================


_PHASE = "7.6"


class DefaultSemanticBuildGraphReader:
    def nodes_of_kind(self, project_id, kind, scope):
        raise NotImplementedYet(
            "SemanticBuildGraphReader.nodes_of_kind", phase=_PHASE
        )

    def edges_from(self, node, edge_kinds, scope):
        raise NotImplementedYet(
            "SemanticBuildGraphReader.edges_from", phase=_PHASE
        )

    def edges_to(self, node, edge_kinds, scope):
        raise NotImplementedYet(
            "SemanticBuildGraphReader.edges_to", phase=_PHASE
        )

    def blast_radius_of(self, change, scope):
        raise NotImplementedYet(
            "SemanticBuildGraphReader.blast_radius_of", phase=_PHASE
        )

    def ci_test_blast_radius(self, change, scope):
        raise NotImplementedYet(
            "SemanticBuildGraphReader.ci_test_blast_radius", phase=_PHASE
        )

    def rollback_dependency_chain(self, change, scope):
        raise NotImplementedYet(
            "SemanticBuildGraphReader.rollback_dependency_chain",
            phase=_PHASE,
        )

    def query_what_breaks_if(self, change, scope):
        raise NotImplementedYet(
            "SemanticBuildGraphReader.query_what_breaks_if", phase=_PHASE
        )


class DefaultSemanticBuildGraphWriter:
    def register_node(self, node, scope):
        raise NotImplementedYet(
            "SemanticBuildGraphWriter.register_node", phase=_PHASE
        )

    def register_edge(self, edge, scope):
        raise NotImplementedYet(
            "SemanticBuildGraphWriter.register_edge", phase=_PHASE
        )

    def invalidate(self, node_ref, scope):
        raise NotImplementedYet(
            "SemanticBuildGraphWriter.invalidate", phase=_PHASE
        )


__all__ = [
    "DefaultSemanticBuildGraphReader",
    "DefaultSemanticBuildGraphWriter",
    "SemanticBuildGraphReader",
    "SemanticBuildGraphWriter",
]
