"""Phase 6.5.2 — RoleRegistry write helpers (session-bound).

Mirrors :mod:`app.cognitive.concepts.writer` (6.3.2) +
:mod:`app.cognitive.timeline.writer` (6.2.2) discipline:

* **Pure tenancy guard** — :func:`assert_role_tenant_match` raises
  :class:`CrossTenantRoleRejected` BEFORE any ``db.add()``.
* **Session-bound helpers** — takes a ``Session`` + a domain
  shape, writes the row + a matching audit row in the same
  session.

**Lazy auto-seed:** :func:`ensure_canonical_seed_in_session` is
called from :class:`RoleStackReader.list_roles` when the tenant
has zero rows AND ``cognitive_roles_enabled`` is on. Inserts
11 canonical role definitions in one transaction + emits one
``cognitive_role_auto_seeded`` audit row.

Idempotency: subsequent calls observe non-zero row count and skip
the seed step. The ``cognitive_role_auto_seeded`` audit fires once
per tenant.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_ROLE_AUTO_SEEDED,
    COGNITIVE_ROLE_DECLARED,
)
from app.cognitive.agents.errors import CrossTenantRoleRejected
from app.cognitive.agents.models import AgentRoleDefinition
from app.cognitive.agents.seed_roles import build_canonical_seed_roles
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_agent_models import AgentRoleDefinitionRow
from app.memory.models import MemoryAudit


# ---------------------------------------------------------------------------
# Tenancy guard.
# ---------------------------------------------------------------------------


def assert_role_tenant_match(scope_tenant: str, row_tenant: str) -> None:
    """Raise :class:`CrossTenantRoleRejected` on mismatch."""
    if scope_tenant != row_tenant:
        raise CrossTenantRoleRejected(
            scope_tenant=scope_tenant,
            row_tenant=row_tenant,
        )


# ---------------------------------------------------------------------------
# Role definition write helper.
# ---------------------------------------------------------------------------


def insert_role_in_session(
    db: Session,
    *,
    scope: TenantScope,
    definition: AgentRoleDefinition,
) -> None:
    """Insert one AgentRoleDefinitionRow + audit row in the same session.

    Tenancy enforced BEFORE any ``db.add()``. Policy payload
    (ToolACL + MemoryScopePolicy + ReflectionPolicy + budget_envelope)
    serialised into the JSON column via ``model_dump(mode='json')``.
    """
    assert_role_tenant_match(scope.tenant_id, definition.tenant_id)

    now = datetime.now(timezone.utc)
    policy_payload = {
        "tool_acl": definition.tool_acl.model_dump(mode="json"),
        "memory_scope": definition.memory_scope.model_dump(mode="json"),
        "reflection_policy": definition.reflection_policy.model_dump(
            mode="json"
        ),
        "budget_envelope": (
            definition.budget_envelope.model_dump(mode="json")
            if definition.budget_envelope is not None
            else None
        ),
    }

    db.add(
        AgentRoleDefinitionRow(
            role_id=definition.role_id,
            tenant_id=definition.tenant_id,
            kind=(
                definition.kind.value
                if hasattr(definition.kind, "value")
                else str(definition.kind)
            ),
            name=definition.name,
            description=definition.description,
            policy_payload=policy_payload,
            metadata_=dict(definition.metadata or {}),
            last_updated_at=now,
        )
    )

    db.add(
        MemoryAudit(
            tenant_id=definition.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_ROLE_DECLARED,
            target_kind="agent_role_definition",
            target_id=definition.role_id,
            details={
                "tenant_id": definition.tenant_id,
                "role_id": definition.role_id,
                "kind": (
                    definition.kind.value
                    if hasattr(definition.kind, "value")
                    else str(definition.kind)
                ),
                "name": definition.name,
                "declared_by": scope.user_id or "system",
            },
        )
    )


# ---------------------------------------------------------------------------
# Lazy auto-seed.
# ---------------------------------------------------------------------------


def ensure_canonical_seed_in_session(
    db: Session,
    *,
    scope: TenantScope,
) -> int:
    """Insert the 11 canonical role definitions for the tenant IF the
    tenant currently has zero rows. Returns the number of rows
    inserted (0 if already seeded; 11 on first call).

    Emits ONE ``cognitive_role_auto_seeded`` audit row when seeding
    fires. Idempotent on subsequent calls (row count check).
    """
    existing = (
        db.query(AgentRoleDefinitionRow)
        .filter(AgentRoleDefinitionRow.tenant_id == scope.tenant_id)
        .count()
    )
    if existing > 0:
        return 0

    seeds = build_canonical_seed_roles(scope.tenant_id)
    for definition in seeds:
        insert_role_in_session(db, scope=scope, definition=definition)

    db.add(
        MemoryAudit(
            tenant_id=scope.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_ROLE_AUTO_SEEDED,
            target_kind="agent_role_definition",
            target_id=f"{scope.tenant_id}:canonical_seed",
            details={
                "tenant_id": scope.tenant_id,
                "seeded_role_count": len(seeds),
            },
        )
    )
    return len(seeds)


__all__ = [
    "assert_role_tenant_match",
    "ensure_canonical_seed_in_session",
    "insert_role_in_session",
]
