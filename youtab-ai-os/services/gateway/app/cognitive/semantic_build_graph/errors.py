"""Errors raised under ``app.cognitive.semantic_build_graph``.

Five typed errors. Per Amendment §D, the four "what-breaks" queries
each have their own typed failure modes so callers can distinguish a
missing-node lookup from a computation-failure or a tenant-boundary
breach.
"""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveSemanticBuildGraphError(CognitiveError):
    """Base for every error raised under
    ``app.cognitive.semantic_build_graph``."""

    error_code: str = "cognitive_semantic_build_graph_error"


class SemanticGraphUnavailable(CognitiveSemanticBuildGraphError):
    """Raised when the graph backend (vector store / graph DB / both)
    is unreachable. Distinct from a missing-node lookup, which is
    :class:`SemanticNodeNotFound`."""

    error_code: str = "cognitive_semantic_graph_unavailable"
    http_status: int | None = 503


class SemanticNodeNotFound(CognitiveSemanticBuildGraphError):
    """Raised when an :class:`SemanticNodeRef` resolves to nothing in
    the graph (e.g. invalidated since registration / never
    registered)."""

    error_code: str = "cognitive_semantic_node_not_found"
    http_status: int | None = 404


class BlastRadiusComputationFailed(CognitiveSemanticBuildGraphError):
    """Raised when a blast-radius / what-breaks-if computation cannot
    complete (timeout / graph traversal failure / too many candidates).

    Carries the partial result via ``.partial`` so callers can decide
    whether to surface the incomplete picture or fail.
    """

    error_code: str = "cognitive_blast_radius_computation_failed"
    http_status: int | None = 503

    def __init__(self, reason: str, partial: object = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.partial = partial


class RollbackChainNonExistent(CognitiveSemanticBuildGraphError):
    """Raised when :meth:`SemanticBuildGraphReader.rollback_dependency_chain`
    is called against a change that has no reversible chain (e.g. an
    irreversible migration with no captured rollback strategy)."""

    error_code: str = "cognitive_rollback_chain_non_existent"
    http_status: int | None = 422


class CrossTenantGraphAccess(CognitiveSemanticBuildGraphError):
    """Raised when a caller attempts to traverse / register / query
    nodes outside the supplied :class:`TenantScope`. Mirrors the
    learning-substrate cross-tenant defence at the graph layer."""

    error_code: str = "cognitive_cross_tenant_graph_access"
    http_status: int | None = 403


__all__ = [
    "BlastRadiusComputationFailed",
    "CognitiveSemanticBuildGraphError",
    "CrossTenantGraphAccess",
    "RollbackChainNonExistent",
    "SemanticGraphUnavailable",
    "SemanticNodeNotFound",
]
