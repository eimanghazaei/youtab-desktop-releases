"""Transaction-local PostgreSQL authority context for row security.

These values are evidence supplied by an already authenticated server path.
They are deliberately local to the current transaction: pooled connections
must never carry one principal's authority into the next request.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session


@dataclass(frozen=True, slots=True)
class DatabasePrincipalContext:
    tenant_id: str
    owner_type: str | None = None
    organization_id: str | None = None
    user_id: str | None = None
    project_id: str | None = None
    agent_id: str | None = None
    workspace_id: str | None = None

    def __post_init__(self) -> None:
        if not self.tenant_id.strip():
            raise ValueError("database principal tenant_id is required")


def apply_database_principal(session: Session, principal: DatabasePrincipalContext) -> None:
    """Bind authenticated authority to only ``session``'s current transaction."""

    if session.get_bind().dialect.name != "postgresql":
        return
    values = {
        "tenant_id": principal.tenant_id,
        "owner_type": principal.owner_type or "",
        "organization_id": principal.organization_id or "",
        "user_id": principal.user_id or "",
        "project_id": principal.project_id or "",
        "agent_id": principal.agent_id or "",
        "workspace_id": principal.workspace_id or "",
    }
    for key, value in values.items():
        session.execute(
            text("SELECT set_config(:name, :value, true)"),
            {"name": f"youtab.{key}", "value": value},
        )


__all__ = ["DatabasePrincipalContext", "apply_database_principal"]
