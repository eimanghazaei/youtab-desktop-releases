"""Phase 6.5.6 — capability-layer adapter for Multi-agent roles.

Wraps the Phase 6.5.2 + 6.5.3 production Default* classes behind
plain async functions taking a
:class:`app.cognitive.protocols.tenant_scope.TenantScope` envelope.

**Purpose:** the 6 capability tiers (chatbot / multi-agent /
autonomous-agent / workflow / IDE copilot / code intelligence) +
Phase 6.7 approval workflow + Phase 6.8 cost-aware router + Phase
7.6 Project Edit Mode consume this adapter rather than
constructing Default* classes directly. Mirrors:

* :mod:`app.cognitive.timeline.adapter` (Phase 6.2.5)
* :mod:`app.cognitive.memory.adapter` (Phase 6.1.9)
* :mod:`app.cognitive.concepts.adapter` (Phase 6.3.6)
* :mod:`app.cognitive.loop.adapter` (Phase 6.4.6)

**Lazy class accessor pattern** — every adapter function resolves
its Default* class via a private ``_<protocol>()`` helper. Tests
inject mocks via ``patch("app.cognitive.agents.adapter._<helper>")``.

**Dormant-by-flag rollout preserved:** every adapter function
delegates to the Default* class instance which checks
``cognitive_roles_enabled`` flag internally. Flag-off (``[]`` /
``None``) flows cleanly.

**Tenancy ironclad:** every adapter function takes
:class:`TenantScope`. The Default* classes enforce tenant binding
via session-bound helpers.

**No new functionality.** Pure wire-through. After Phase 6.5.6
lands, capability-layer + Phase 6.6/6.7/6.8/7.6 consumers import
from ``app.cognitive.agents.adapter`` rather than the protocol
Default* classes directly.

**Behavioural-pattern discipline preserved:** every function
operates on observable role contracts + tool registrations.
Anti-emotion AST guard (6.3.3 pattern) covers this module via the
agents package-level scan.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from app.cognitive.agents.models import (
    AgentRoleDefinition,
    AgentRoleKind,
    AgentRoleRef,
    ToolACL,
    ToolCategory,
    ToolRegistration,
)
from app.cognitive.protocols.tenant_scope import TenantScope

if TYPE_CHECKING:
    from app.cognitive.agents.protocols import (
        AgentRoleContract,
        RoleRegistry,
        RoleResolver,
        ToolRegistry,
    )
    from app.cognitive.loop.models import FailClosedMarker
    from app.cognitive.concepts.models import DecisionPattern


# ---------------------------------------------------------------------------
# Lazy class accessors — keep import-time graph small for tests.
# ---------------------------------------------------------------------------


def _role_registry() -> "RoleRegistry":
    from app.cognitive.agents.protocols import DefaultRoleRegistry

    return DefaultRoleRegistry()


def _role_resolver() -> "RoleResolver":
    from app.cognitive.agents.protocols import DefaultRoleResolver

    return DefaultRoleResolver()


def _tool_registry() -> "ToolRegistry":
    from app.cognitive.agents.protocols import DefaultToolRegistry

    return DefaultToolRegistry()


# ===========================================================================
# 1. RoleRegistry (Phase 6.5.2).
# ===========================================================================


async def declare_role(
    *,
    definition: AgentRoleDefinition,
    scope: TenantScope,
) -> None:
    """Persist one role contract + emit cognitive_role_declared audit.
    Admin-only surface; not exposed at user API."""
    _role_registry().declare_role(definition, scope)


async def get_role(
    *,
    role_ref: AgentRoleRef,
    scope: TenantScope,
) -> AgentRoleDefinition | None:
    """Read one role contract by ref. Flag-off returns ``None``."""
    return _role_registry().get_role(role_ref, scope)


async def list_roles(
    *,
    scope: TenantScope,
    kind: AgentRoleKind | None = None,
) -> list[AgentRoleDefinition]:
    """Read all roles for the tenant (optionally filtered by kind).
    Lazy auto-seeds the 11 canonical roles on first call per tenant.
    Flag-off returns ``[]``."""
    return _role_registry().list_roles(scope, kind=kind)


# ===========================================================================
# 2. RoleResolver (Phase 6.5.2).
# ===========================================================================


async def resolve_role_for_action(
    *,
    action_class: str,
    scope: TenantScope,
) -> AgentRoleRef | None:
    """Resolve action_class to its preferred role. Flag-off returns ``None``."""
    return _role_resolver().resolve_role_for_action(action_class, scope)


async def resolve_chain_for_workflow(
    *,
    workflow_kind: str,
    scope: TenantScope,
) -> list[AgentRoleRef]:
    """Resolve workflow_kind to its role chain. Flag-off returns ``[]``."""
    return _role_resolver().resolve_chain_for_workflow(workflow_kind, scope)


# ===========================================================================
# 3. ToolRegistry (Phase 6.5.3).
# ===========================================================================


async def register_tool(
    *,
    tool: ToolRegistration,
    scope: TenantScope,
) -> None:
    """Persist one tool catalog row + emit cognitive_tool_registered.
    Admin-only surface; not exposed at user API."""
    _tool_registry().register_tool(tool, scope)


async def get_tool(
    *,
    tool_name: str,
    scope: TenantScope,
) -> ToolRegistration | None:
    """Read one tool catalog row by tool_name. Flag-off returns ``None``."""
    return _tool_registry().get_tool(tool_name, scope)


async def list_tools(
    *,
    scope: TenantScope,
    category: ToolCategory | None = None,
) -> list[ToolRegistration]:
    """Read all tool catalog rows for the tenant.
    Lazy auto-seeds 15 canonical tools on first call per tenant.
    Flag-off returns ``[]``."""
    return _tool_registry().list_tools(scope, category=category)


# ===========================================================================
# 4. AgentRoleContract (Phase 6.6.2 ★).
# ===========================================================================


def _agent_role_contract() -> "AgentRoleContract":
    from app.cognitive.agents.contract import DefaultAgentRoleContract

    return DefaultAgentRoleContract()


async def resolve_role_acl_async(
    *,
    role_ref: AgentRoleRef,
    scope: TenantScope,
) -> "ToolACL | None":
    """Return the role's :class:`ToolACL` via the Phase 6.6.2 read-through.

    Returns ``None`` when ``cognitive_roles_enabled`` is off OR the
    role row is absent for the tenant. Otherwise returns the
    :class:`ToolACL` shape.

    Phase 6.7 approval workflow + Phase 7.M memory inspector consume
    this to inspect per-role tool boundaries without instantiating
    :class:`DefaultAgentRoleContract` directly. Per ADR 0013.
    """
    return _agent_role_contract().tool_acl_for(role_ref, scope)


async def enforce_tool_acl_async(
    *,
    role_id: str,
    tool_id: str,
    scope: TenantScope,
) -> "FailClosedMarker | None":
    """Structural per-role ACL gate for capability-layer consumers.

    Returns ``None`` when the tool IS allowed for the role (or the
    substrate is dormant — flag off / role absent / open-by-policy).
    Returns a populated :class:`FailClosedMarker` when the tool is
    NOT in the role's allowed-tools set (the caller is expected to
    fail-closed on the marker per ADR 0014 + Operating Principle 11).

    This is the structural twin of the Phase 6.6.4 act-step ACL
    enforcement seam — designed for consumers OUTSIDE the cognitive
    loop (e.g. Phase 6.7 approval queue, Phase 7.M inspector, Phase
    7.6 Project Edit Mode capability layer) that need the same
    fail-closed semantics without going through ``LoopRunner``.

    Dormant-by-flag semantics:

    * Flag off / role unresolved → returns ``None`` (no enforcement;
      the substrate is dormant). The caller cannot distinguish
      "allowed" from "dormant" from this return alone; that is the
      operator-locked design — the substrate is genuinely inactive
      when off, and downstream behaviour should be identical to
      pre-Phase-6.6.

    * Role resolved + tool in allowed_tools → returns ``None``.

    * Role resolved + tool NOT in allowed_tools → returns marker.
    """
    from app.cognitive.loop.models import FailClosedMarker

    role_ref = AgentRoleRef(role_id=role_id, tenant_id=scope.tenant_id)
    tool_acl = _agent_role_contract().tool_acl_for(role_ref, scope)
    if tool_acl is None:
        # Dormant: flag off OR role row absent. No enforcement.
        return None
    if tool_id in tool_acl.allowed_tools and tool_id not in tool_acl.denied_tools:
        return None
    # Tool not allowed — fail-closed.
    return FailClosedMarker(
        trigger="tool_acl_denied",
        role_id=role_id,
        subject_id=tool_id,
        reservation_phase="6.6",
    )


# ===========================================================================
# 5. DecisionPatternMiner per-role bridge (Phase 6.6.3).
# ===========================================================================


async def mine_patterns_for_role_async(
    *,
    user_id: str,
    scope: TenantScope,
    role_id: str | None = None,
) -> "list[DecisionPattern]":
    """Cross-sibling bridge to :mod:`app.cognitive.concepts.adapter`.

    Capability-layer consumers that already hold an
    :mod:`app.cognitive.agents.adapter` import get the per-role
    decision-pattern read without a second cross-sibling import.
    Delegates to :func:`concepts.adapter.patterns_for` which applies
    the Phase 6.6.3 per-role dimension filter when ``role_id`` is
    set + emits ``cognitive_decision_pattern_filtered_by_role``
    when at least one pattern is dropped.

    Flag-off (``cognitive_concepts_enabled=False``) returns ``[]``.
    """
    from app.cognitive.concepts import adapter as concepts_adapter

    return await concepts_adapter.patterns_for(
        user_id=user_id, scope=scope, role_id=role_id
    )


__all__ = [
    "declare_role",
    "enforce_tool_acl_async",
    "get_role",
    "get_tool",
    "list_roles",
    "list_tools",
    "mine_patterns_for_role_async",
    "register_tool",
    "resolve_chain_for_workflow",
    "resolve_role_acl_async",
    "resolve_role_for_action",
]
