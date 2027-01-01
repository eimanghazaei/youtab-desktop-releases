"""Errors raised under ``app.cognitive.agents``."""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveAgentsError(CognitiveError):
    error_code: str = "cognitive_agents_error"


class RoleNotFound(CognitiveAgentsError):
    error_code: str = "cognitive_role_not_found"
    http_status: int | None = 404


class RoleAlreadyRegistered(CognitiveAgentsError):
    error_code: str = "cognitive_role_already_registered"
    http_status: int | None = 409


class ToolNotInACL(CognitiveAgentsError):
    """Raised when a role tries to invoke a tool absent from its
    :class:`ToolACL`. The cognitive-layer mirror of agent
    PermissionDenied."""

    error_code: str = "cognitive_tool_not_in_acl"
    http_status: int | None = 403


class RoleContractInvalid(CognitiveAgentsError):
    """Raised when a role definition fails structural validation
    (e.g. memory scope references unknown category, budget envelope
    is malformed, reflection policy missing required field)."""

    error_code: str = "cognitive_role_contract_invalid"
    http_status: int | None = 422


class CrossTenantRoleRejected(CognitiveAgentsError):
    """Raised when a role-substrate operation is invoked with a
    domain shape whose ``tenant_id`` does not match the scope's
    ``tenant_id``. Mirrors :class:`CrossTenantConceptRejected`
    (6.3.2) + :class:`CrossTenantTimelineRejected` (6.2.2).
    """

    error_code: str = "cognitive_cross_tenant_role_rejected"
    http_status: int | None = 403

    def __init__(
        self,
        *,
        scope_tenant: str,
        row_tenant: str,
    ) -> None:
        super().__init__(
            f"cross-tenant role operation rejected: "
            f"scope_tenant={scope_tenant!r} row_tenant={row_tenant!r}"
        )
        self.scope_tenant = scope_tenant
        self.row_tenant = row_tenant


__all__ = [
    "CognitiveAgentsError",
    "CrossTenantRoleRejected",
    "RoleAlreadyRegistered",
    "RoleContractInvalid",
    "RoleNotFound",
    "ToolNotInACL",
]
