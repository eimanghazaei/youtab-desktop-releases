"""Phase 6.5 Commit 6.5.1 — bounded-execution policies for Multi-agent roles.

Discipline pattern mirrors :mod:`app.cognitive.concepts.limits`
(Phase 6.3.1), :mod:`app.cognitive.loop.limits` (Phase 6.4.1), and
:mod:`app.cognitive.timeline.limits` (Phase 6.2.1):

* Resolved through :mod:`app.core.limits_policy`, which is declared in
  ``docker-compose.production.yml`` so the variable actually reaches the
  container — before Owner mandate §7 every name here was declared in no
  compose file at all, and the "env-var configurable" claim above was false
  as deployed.
* An empty or invalid value is treated as UNSET and **logged**, never
  silently swallowed, and never read as ``0``.
* A limit whose value is ``None`` asserts no artificial ceiling; consumers
  compare through :func:`app.core.limits_policy.exceeds`.
* Setting the variable to ``unbounded`` removes the ceiling at runtime.
* Every resolution is reported by
  :func:`app.core.limits_policy.effective_limits`.
* Every limit has a typed exception inheriting from
  :class:`AgentLimitExceeded`.
"""

from __future__ import annotations

from typing import Final

from app.core.limits_policy import resolve_int, resolve_int_required


# ---------------------------------------------------------------------------
# Limits — 4 constants per design doc section 5.
# ---------------------------------------------------------------------------


MAX_ROLES_PER_TENANT: Final[int | None] = resolve_int(
    "AGENT_MAX_ROLES_PER_TENANT",
    default=50,
    constant="MAX_ROLES_PER_TENANT",
    module="app.cognitive.agents.limits",
    allow_unbounded=True,
)
"""Maximum role definitions returned by
:meth:`RoleRegistry.list_roles`. Beyond this, the registry
truncates AND emits an audit row."""


MAX_TOOLS_PER_TENANT: Final[int | None] = resolve_int(
    "AGENT_MAX_TOOLS_PER_TENANT",
    default=200,
    constant="MAX_TOOLS_PER_TENANT",
    module="app.cognitive.agents.limits",
    allow_unbounded=True,
)
"""Upper bound on rows in ``agent_tool_registry`` per tenant.
Admin-only mutation surface (Phase 7.M); ordinary callers cannot
exceed this."""


MAX_WORKFLOW_CHAIN_DEPTH: Final[int] = resolve_int_required(
    "AGENT_MAX_WORKFLOW_CHAIN_DEPTH",
    default=12,
    constant="MAX_WORKFLOW_CHAIN_DEPTH",
    module="app.cognitive.agents.limits",
)
"""Maximum role chain length returned by
:meth:`RoleResolver.resolve_chain_for_workflow`."""


MAX_TOOL_NAME_BYTES: Final[int] = resolve_int_required(
    "AGENT_MAX_TOOL_NAME_BYTES",
    default=64,
    constant="MAX_TOOL_NAME_BYTES",
    module="app.cognitive.agents.limits",
)
"""Defensive bound on tool name input. The Postgres column is
``VARCHAR(64)``; this constant mirrors that bound at the Python
layer for early validation."""


# ---------------------------------------------------------------------------
# Exception hierarchy.
# ---------------------------------------------------------------------------


class AgentLimitExceeded(Exception):
    """Base for every agent-bounded-execution limit exception."""

    error_code: str = "agent_limit_exceeded"
    http_status: int | None = 413


class RolesPerTenantExceeded(AgentLimitExceeded):
    """Tenant exceeds :data:`MAX_ROLES_PER_TENANT`."""

    error_code: str = "agent_roles_per_tenant_exceeded"


class ToolsPerTenantExceeded(AgentLimitExceeded):
    """Tenant exceeds :data:`MAX_TOOLS_PER_TENANT`."""

    error_code: str = "agent_tools_per_tenant_exceeded"


class WorkflowChainDepthExceeded(AgentLimitExceeded):
    """``resolve_chain_for_workflow`` chain exceeds
    :data:`MAX_WORKFLOW_CHAIN_DEPTH`."""

    error_code: str = "agent_workflow_chain_depth_exceeded"


class ToolNameTooLong(AgentLimitExceeded):
    """Tool name exceeds :data:`MAX_TOOL_NAME_BYTES`."""

    error_code: str = "agent_tool_name_too_long"


__all__ = [
    "AgentLimitExceeded",
    "MAX_ROLES_PER_TENANT",
    "MAX_TOOLS_PER_TENANT",
    "MAX_TOOL_NAME_BYTES",
    "MAX_WORKFLOW_CHAIN_DEPTH",
    "RolesPerTenantExceeded",
    "ToolNameTooLong",
    "ToolsPerTenantExceeded",
    "WorkflowChainDepthExceeded",
]
