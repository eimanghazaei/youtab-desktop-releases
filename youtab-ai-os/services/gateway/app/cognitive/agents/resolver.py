"""Phase 6.5.2 — RoleResolverImpl.

Production wiring of :class:`RoleResolver`. Consults the in-code
``ACTION_TO_ROLE`` + ``WORKFLOW_CHAINS`` mappings + emits
``cognitive_role_resolved_for_action`` audit on non-None resolution.

**Tenant resolution:** the resolver returns an
:class:`AgentRoleRef` whose ``role_id`` is the canonical
``f"role_{kind.value}_default"`` (matches the seed_roles
constructor). Tenants that overrode a role with a custom row
still get the canonical ID — the registry's ``get_role`` then
returns the tenant's override.

Phase 6.6+ may extend the resolver with tenant-specific routing
(e.g. a tenant prefers a specialised `proposer_secure` role over
the default proposer).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_ROLE_RESOLVED_FOR_ACTION,
)
from app.cognitive.agents.models import AgentRoleRef
from app.cognitive.agents.resolver_mappings import (
    resolve_chain_or_none,
    resolve_role_or_none,
)

if TYPE_CHECKING:
    from app.cognitive.protocols.tenant_scope import TenantScope


_RESOLVER_VERSION: str = "v1_in_code_mappings"


class RoleResolverImpl:
    """Production RoleResolver."""

    def resolve_role_for_action(
        self,
        action_class: str,
        scope: "TenantScope",
    ) -> AgentRoleRef | None:
        kind = resolve_role_or_none(action_class)
        if kind is None:
            return None

        ref = AgentRoleRef(
            role_id=f"role_{kind.value}_default",
            tenant_id=scope.tenant_id,
        )
        self._maybe_emit_audit(
            scope=scope,
            action_class=action_class,
            resolved_kind=kind.value,
        )
        return ref

    def resolve_chain_for_workflow(
        self,
        workflow_kind: str,
        scope: "TenantScope",
    ) -> list[AgentRoleRef]:
        chain = resolve_chain_or_none(workflow_kind)
        return [
            AgentRoleRef(
                role_id=f"role_{kind.value}_default",
                tenant_id=scope.tenant_id,
            )
            for kind in chain
        ]

    def _maybe_emit_audit(
        self,
        *,
        scope: "TenantScope",
        action_class: str,
        resolved_kind: str,
    ) -> None:
        try:
            from app.db.database import SessionLocal
            from app.memory.models import MemoryAudit

            with SessionLocal() as db:
                db.add(
                    MemoryAudit(
                        tenant_id=scope.tenant_id,
                        actor=scope.user_id or "system",
                        action=COGNITIVE_ROLE_RESOLVED_FOR_ACTION,
                        target_kind="agent_role_resolution",
                        target_id=f"{scope.tenant_id}:{action_class}",
                        details={
                            "tenant_id": scope.tenant_id,
                            "action_class": action_class,
                            "resolved_role_kind": resolved_kind,
                            "resolver_version": _RESOLVER_VERSION,
                        },
                    )
                )
                db.commit()
        except Exception:  # noqa: BLE001
            # Best-effort audit; never fail resolution because audit
            # DB is transiently unavailable.
            pass


__all__ = ["RoleResolverImpl"]
