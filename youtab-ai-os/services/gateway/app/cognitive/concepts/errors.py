"""Errors raised under ``app.cognitive.concepts``."""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveConceptsError(CognitiveError):
    error_code: str = "cognitive_concepts_error"


class GoalNotFound(CognitiveConceptsError):
    error_code: str = "cognitive_goal_not_found"
    http_status: int | None = 404


class ConceptShapeInvalid(CognitiveConceptsError):
    error_code: str = "cognitive_concept_shape_invalid"
    http_status: int | None = 422


class CrossTenantConceptRejected(CognitiveConceptsError):
    """Raised when a concept-substrate operation is invoked with a
    domain shape whose ``tenant_id`` does not match the scope's
    ``tenant_id``. Mirrors :class:`CrossTenantTimelineRejected`
    (Phase 6.2.2) — never raised by happy-path code.

    Carries both tenants for forensic audit. Caller MUST NOT log
    the raw shape to user-facing logs (potential cross-tenant
    leakage via error messages).
    """

    error_code: str = "cognitive_cross_tenant_concept_rejected"
    http_status: int | None = 403

    def __init__(
        self,
        *,
        scope_tenant: str,
        row_tenant: str,
    ) -> None:
        super().__init__(
            f"cross-tenant concept operation rejected: "
            f"scope_tenant={scope_tenant!r} row_tenant={row_tenant!r}"
        )
        self.scope_tenant = scope_tenant
        self.row_tenant = row_tenant


__all__ = [
    "CognitiveConceptsError",
    "ConceptShapeInvalid",
    "CrossTenantConceptRejected",
    "GoalNotFound",
]
