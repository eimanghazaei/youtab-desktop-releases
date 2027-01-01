"""Errors raised under ``app.cognitive.architecture_intent``."""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveArchitectureIntentError(CognitiveError):
    """Base for every error raised under
    ``app.cognitive.architecture_intent``."""

    error_code: str = "cognitive_architecture_intent_error"


class IntentRegistryUnavailable(CognitiveArchitectureIntentError):
    error_code: str = "cognitive_intent_registry_unavailable"
    http_status: int | None = 503


class IntentNotFound(CognitiveArchitectureIntentError):
    error_code: str = "cognitive_intent_not_found"
    http_status: int | None = 404


class CrossTenantIntentAccess(CognitiveArchitectureIntentError):
    """Mirrors the cross-tenant defence at the intent layer. The
    architectural-philosophy of tenant A is not visible to tenant B."""

    error_code: str = "cognitive_cross_tenant_intent_access"
    http_status: int | None = 403


class IntentRevocationRefused(CognitiveArchitectureIntentError):
    """Raised when :meth:`ArchitectureIntentWriter.revoke_intent` is
    refused — e.g. the intent is referenced by an active boundary
    that itself has not been revoked, or the operator lacks the
    required scope for revocation."""

    error_code: str = "cognitive_intent_revocation_refused"
    http_status: int | None = 409


class BoundaryConflict(CognitiveArchitectureIntentError):
    """Raised when a declared :class:`ArchitectureBoundary` conflicts
    with an existing boundary (overlapping scopes with contradictory
    allowed / denied crossings)."""

    error_code: str = "cognitive_boundary_conflict"
    http_status: int | None = 409


__all__ = [
    "BoundaryConflict",
    "CognitiveArchitectureIntentError",
    "CrossTenantIntentAccess",
    "IntentNotFound",
    "IntentRegistryUnavailable",
    "IntentRevocationRefused",
]
