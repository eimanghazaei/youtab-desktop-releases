"""``cognitive/semantic_build_graph/`` — Amendment §D (addendum 6.0.0.2).

**Load-bearing.** Repository-wide semantic dependency graph that
spans far beyond static import / call graphs:

* 14 node kinds — code symbols, modules, packages, deployment units,
  infrastructure components, schema tables + migrations, service
  endpoints, agent roles, tools, CI pipeline steps, test targets,
  runtime services, configuration artifacts.
* 13 edge kinds — imports, calls, runtime_depends_on,
  deploys_alongside, schema_modifies, schema_referenced_by,
  service_calls, agent_invokes_tool, ci_runs, test_covers, owns,
  configures, supersedes.

The four load-bearing query methods (per Amendment §D) answer the
core question *"if this changes, what actually breaks?"*:

1. :meth:`SemanticBuildGraphReader.blast_radius_of` — multi-domain
   impact (code + deployment + schema + service + CI + tests).
2. :meth:`SemanticBuildGraphReader.ci_test_blast_radius` — the CI /
   test subset (Phase 6.8 cost-of-change estimation).
3. :meth:`SemanticBuildGraphReader.rollback_dependency_chain` —
   auditable rollback plan with per-step reversibility.
4. :meth:`SemanticBuildGraphReader.query_what_breaks_if` — the graded
   answer (would_break / probably_breaks / possibly_affects + per-
   finding rationale).

Anti-shrink: removing any of these four methods or any field of
:class:`BlastRadius` / :class:`WhatBreaksReport` / :class:`RollbackChain`
requires a ROADMAP scope-reduction row. Property tests assert the
surface.

Wired by: Phase 6.7 (approval workflow consumes ``blast_radius_of``
for irreversible-action gating), Phase 6.8 (cost-aware router
consults ``ci_test_blast_radius``), Phase 7.6 (Project Edit Mode
consumes ``query_what_breaks_if`` for diff review), future migration-
safety phases.
"""
from __future__ import annotations

from app.cognitive.semantic_build_graph.errors import (
    BlastRadiusComputationFailed,
    CognitiveSemanticBuildGraphError,
    CrossTenantGraphAccess,
    RollbackChainNonExistent,
    SemanticGraphUnavailable,
    SemanticNodeNotFound,
)
from app.cognitive.semantic_build_graph.models import (
    BlastRadius,
    EdgeDeclaration,
    EdgeKind,
    NodeKind,
    RollbackChain,
    RollbackStep,
    SemanticChangeRef,
    SemanticEdge,
    SemanticNode,
    SemanticNodeRef,
    WhatBreaksReport,
)
from app.cognitive.semantic_build_graph.protocols import (
    DefaultSemanticBuildGraphReader,
    DefaultSemanticBuildGraphWriter,
    SemanticBuildGraphReader,
    SemanticBuildGraphWriter,
)


__all__ = [
    "BlastRadius",
    "BlastRadiusComputationFailed",
    "CognitiveSemanticBuildGraphError",
    "CrossTenantGraphAccess",
    "DefaultSemanticBuildGraphReader",
    "DefaultSemanticBuildGraphWriter",
    "EdgeDeclaration",
    "EdgeKind",
    "NodeKind",
    "RollbackChain",
    "RollbackChainNonExistent",
    "RollbackStep",
    "SemanticBuildGraphReader",
    "SemanticBuildGraphWriter",
    "SemanticChangeRef",
    "SemanticEdge",
    "SemanticGraphUnavailable",
    "SemanticNode",
    "SemanticNodeNotFound",
    "SemanticNodeRef",
    "WhatBreaksReport",
]
