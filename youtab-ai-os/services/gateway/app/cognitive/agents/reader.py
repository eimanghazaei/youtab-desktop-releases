"""Phase 6.5.2 — RoleRegistry read helpers (session-bound)."""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.cognitive.agents.limits import MAX_ROLES_PER_TENANT
from app.cognitive.agents.models import (
    AgentRoleDefinition,
    AgentRoleKind,
    AgentRoleRef,
    MemoryScopePolicy,
    ReflectionFrequency,
    ReflectionPolicy,
    ToolACL,
)
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_agent_models import AgentRoleDefinitionRow


def _row_to_definition(row: AgentRoleDefinitionRow) -> AgentRoleDefinition:
    """Rehydrate an ORM row into AgentRoleDefinition.

    Reconstructs ToolACL / MemoryScopePolicy / ReflectionPolicy from
    the ``policy_payload`` JSON column.
    """
    payload = row.policy_payload or {}
    tool_acl = ToolACL.model_validate(payload.get("tool_acl") or {})
    memory_scope = MemoryScopePolicy.model_validate(
        payload.get("memory_scope") or {}
    )
    reflection_dict = payload.get("reflection_policy") or {}
    reflection_policy = ReflectionPolicy(
        frequency=ReflectionFrequency(
            reflection_dict.get("frequency", "on_failure_only")
        ),
        mandatory_fields=tuple(reflection_dict.get("mandatory_fields", ())),
        surface_to_next_context=reflection_dict.get(
            "surface_to_next_context", True
        ),
    )
    return AgentRoleDefinition(
        role_id=row.role_id,
        tenant_id=row.tenant_id,
        kind=AgentRoleKind(row.kind),
        name=row.name,
        description=row.description,
        tool_acl=tool_acl,
        memory_scope=memory_scope,
        reflection_policy=reflection_policy,
        metadata=dict(row.metadata_ or {}),
    )


def get_role_in_session(
    db: Session,
    *,
    scope: TenantScope,
    role_ref: AgentRoleRef,
) -> AgentRoleDefinition | None:
    """Read one role definition by ref; tenant-scoped."""
    if role_ref.tenant_id != scope.tenant_id:
        return None
    row = (
        db.query(AgentRoleDefinitionRow)
        .filter(
            AgentRoleDefinitionRow.role_id == role_ref.role_id,
            AgentRoleDefinitionRow.tenant_id == scope.tenant_id,
        )
        .one_or_none()
    )
    return _row_to_definition(row) if row is not None else None


def list_roles_in_session(
    db: Session,
    *,
    scope: TenantScope,
    kind: AgentRoleKind | None = None,
) -> list[AgentRoleDefinition]:
    """Read all roles for the tenant (optionally filtered by kind).

    Truncated at :data:`MAX_ROLES_PER_TENANT`. Sorted by name for
    stable ordering across tests + dashboards.
    """
    q = db.query(AgentRoleDefinitionRow).filter(
        AgentRoleDefinitionRow.tenant_id == scope.tenant_id
    )
    if kind is not None:
        q = q.filter(AgentRoleDefinitionRow.kind == kind.value)
    q = q.order_by(AgentRoleDefinitionRow.name).limit(MAX_ROLES_PER_TENANT)
    return [_row_to_definition(r) for r in q.all()]


__all__ = [
    "get_role_in_session",
    "list_roles_in_session",
]
