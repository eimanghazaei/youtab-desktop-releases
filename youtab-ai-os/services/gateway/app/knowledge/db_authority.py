"""Bind authenticated Knowledge authority to one PostgreSQL transaction."""

from __future__ import annotations

from app.db.principal_context import DatabasePrincipalContext, apply_database_principal
from app.knowledge.domains import KnowledgeDomainScope
from sqlalchemy.orm import Session


def apply_knowledge_principal(session: Session, principal: KnowledgeDomainScope) -> None:
    """Apply server-owned Knowledge scope; target resource fields are never authority."""

    apply_database_principal(
        session,
        DatabasePrincipalContext(
            tenant_id=principal.tenant_id,
            owner_type=principal.owner_type.value,
            organization_id=principal.organization_id,
            user_id=principal.user_id,
            project_id=principal.project_id,
            agent_id=principal.agent_id,
        ),
    )


__all__ = ["apply_knowledge_principal"]
