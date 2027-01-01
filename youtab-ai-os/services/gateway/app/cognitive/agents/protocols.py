"""Agent role-contract protocols + skeleton defaults.

Three protocols:

* :class:`RoleRegistry` — declare / lookup / list role contracts.
* :class:`RoleResolver` — given an action class, resolve the
  preferred role.
* :class:`AgentRoleContract` — read-only view of a role's contract
  used by downstream consumers (cognitive loop, approval workflow).
"""

from __future__ import annotations

from typing import Protocol

from app.cognitive.agents.models import (
    AgentRoleDefinition,
    AgentRoleKind,
    AgentRoleRef,
    MemoryScopePolicy,
    ReflectionPolicy,
    ToolACL,
)
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope


class RoleRegistry(Protocol):
    def declare_role(self, definition: AgentRoleDefinition, scope: TenantScope) -> None: ...

    def get_role(
        self, role_ref: AgentRoleRef, scope: TenantScope
    ) -> AgentRoleDefinition | None: ...

    def list_roles(
        self, scope: TenantScope, *, kind: AgentRoleKind | None = None
    ) -> list[AgentRoleDefinition]: ...


class RoleResolver(Protocol):
    """Resolves an action class to its preferred role.

    Phase 6.5 wires the production resolver. Default raises
    :class:`NotImplementedYet`.
    """

    def resolve_role_for_action(
        self, action_class: str, scope: TenantScope
    ) -> AgentRoleRef | None: ...

    def resolve_chain_for_workflow(
        self, workflow_kind: str, scope: TenantScope
    ) -> list[AgentRoleRef]: ...


class AgentRoleContract(Protocol):
    """Read-only contract view consumed by downstream cognitive layers.

    Phase 6.4 cognitive loop, Phase 6.7 approval workflow, Phase 6.8
    cost-aware router all consult role contracts via this surface.
    """

    def tool_acl_for(self, role_ref: AgentRoleRef, scope: TenantScope) -> ToolACL | None: ...
    def memory_scope_for(
        self, role_ref: AgentRoleRef, scope: TenantScope
    ) -> MemoryScopePolicy | None: ...
    def reflection_policy_for(
        self, role_ref: AgentRoleRef, scope: TenantScope
    ) -> ReflectionPolicy | None: ...
    # ADR 0014 component 3 read surface. Part of the protocol rather
    # than only the default impl: the ADR is operator-locked and
    # non-negotiable, so any future AgentRoleContract must answer
    # "does this role require claim verification?" — an implementation
    # that cannot answer it cannot host the claim gate.
    def verification_required_for(
        self, role_ref: AgentRoleRef, scope: TenantScope
    ) -> bool | None: ...


# ---------------------------------------------------------------------------
# Defaults.
# ---------------------------------------------------------------------------


_PHASE_REGISTRY = "6.5"
_PHASE_PERMISSION = "6.6"


class DefaultRoleRegistry:
    """Phase 6.5.2 ★ — production RoleRegistry.

    Delegates to :mod:`app.cognitive.agents.writer` (declare_role) +
    :mod:`app.cognitive.agents.reader` (get_role / list_roles).
    Lazy auto-seed of 11 canonical roles on first list_roles when
    the tenant has zero rows + cognitive_roles_enabled is on.
    """

    def declare_role(self, definition, scope):
        from app.cognitive.agents.writer import insert_role_in_session
        from app.cognitive.feature_flags import is_flag_enabled
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_roles_enabled"):
            return None
        with SessionLocal() as db:
            insert_role_in_session(db, scope=scope, definition=definition)
            db.commit()
        return None

    def get_role(self, role_ref, scope):
        from app.cognitive.agents.reader import get_role_in_session
        from app.cognitive.feature_flags import is_flag_enabled
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_roles_enabled"):
            return None
        with SessionLocal() as db:
            return get_role_in_session(db, scope=scope, role_ref=role_ref)

    def list_roles(self, scope, *, kind=None):
        from app.cognitive.agents.reader import list_roles_in_session
        from app.cognitive.agents.writer import ensure_canonical_seed_in_session
        from app.cognitive.feature_flags import is_flag_enabled
        from app.db.database import SessionLocal

        if not is_flag_enabled(scope.tenant_id, "cognitive_roles_enabled"):
            return []
        with SessionLocal() as db:
            seeded_count = ensure_canonical_seed_in_session(db, scope=scope)
            if seeded_count > 0:
                db.commit()
            return list_roles_in_session(db, scope=scope, kind=kind)


class DefaultRoleResolver:
    """Phase 6.5.2 ★ — production RoleResolver.

    Delegates to :class:`app.cognitive.agents.resolver.RoleResolverImpl`.
    """

    def resolve_role_for_action(self, action_class, scope):
        from app.cognitive.agents.resolver import RoleResolverImpl
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_roles_enabled"):
            return None
        return RoleResolverImpl().resolve_role_for_action(action_class, scope)

    def resolve_chain_for_workflow(self, workflow_kind, scope):
        from app.cognitive.agents.resolver import RoleResolverImpl
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_roles_enabled"):
            return []
        return RoleResolverImpl().resolve_chain_for_workflow(workflow_kind, scope)


# DefaultAgentRoleContract production impl lives in
# app.cognitive.agents.contract (Phase 6.6.2 ★). Re-export at file tail.


# ---------------------------------------------------------------------------
# Phase 6.5.3 — ToolRegistry protocol + DefaultToolRegistry.
# ---------------------------------------------------------------------------


class ToolRegistry(Protocol):
    """Canonical tool catalog protocol.

    Phase 6.5.3 ships :class:`DefaultToolRegistry` production
    impl + lazy auto-seed of 15 v1 tools on first
    :meth:`list_tools` call per tenant. Phase 7.M admin surface
    adds tenant-specific extensions later.
    """

    def register_tool(
        self,
        tool,
        scope: TenantScope,
    ) -> None: ...

    def get_tool(
        self,
        tool_name: str,
        scope: TenantScope,
    ) -> object | None: ...

    def list_tools(
        self,
        scope: TenantScope,
        *,
        category=None,
    ) -> list: ...


class DefaultToolRegistry:
    """Phase 6.5.3 — production ToolRegistry.

    Delegates to :class:`app.cognitive.agents.tool_registry.ToolRegistryImpl`.
    Reads ``cognitive_roles_enabled`` flag first; flag-off returns
    [] / None.
    """

    def register_tool(self, tool, scope):
        from app.cognitive.agents.tool_registry import ToolRegistryImpl
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_roles_enabled"):
            return None
        ToolRegistryImpl().register_tool(tool, scope)
        return None

    def get_tool(self, tool_name, scope):
        from app.cognitive.agents.tool_registry import ToolRegistryImpl
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_roles_enabled"):
            return None
        return ToolRegistryImpl().get_tool(tool_name, scope)

    def list_tools(self, scope, *, category=None):
        from app.cognitive.agents.tool_registry import ToolRegistryImpl
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_roles_enabled"):
            return []
        return ToolRegistryImpl().list_tools(scope, category=category)


# ---------------------------------------------------------------------------
# Phase 6.6.2 ★ — DefaultAgentRoleContract re-export from contract.py.
# ---------------------------------------------------------------------------

from app.cognitive.agents.contract import (  # noqa: E402
    DefaultAgentRoleContract,
)


__all__ = [
    "AgentRoleContract",
    "DefaultAgentRoleContract",
    "DefaultRoleRegistry",
    "DefaultRoleResolver",
    "DefaultToolRegistry",
    "RoleRegistry",
    "RoleResolver",
    "ToolRegistry",
]
