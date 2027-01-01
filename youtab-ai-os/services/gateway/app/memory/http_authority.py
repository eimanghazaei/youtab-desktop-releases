"""HTTP admission adapter for private personal-Memory workspace authority."""

from __future__ import annotations

from collections.abc import Iterable

from app.memory.workspace_authority import (
    MemoryWorkspaceAuthorityDeniedError,
    MemoryWorkspaceAuthorityUnavailableError,
    resolve_private_memory_workspace,
)
from app.office.enums import WorkspaceCapability
from app.office.scope import WorkspaceScope
from fastapi import HTTPException


def require_private_memory_workspace_http(
    *,
    principal_user_id: str,
    required_capabilities: Iterable[WorkspaceCapability],
) -> WorkspaceScope:
    """Map a server-side authority decision onto the stable HTTP contract."""

    try:
        return resolve_private_memory_workspace(
            principal_user_id=principal_user_id,
            required_capabilities=required_capabilities,
        )
    except MemoryWorkspaceAuthorityUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="memory_workspace_authority_unavailable",
        ) from exc
    except MemoryWorkspaceAuthorityDeniedError as exc:
        raise HTTPException(status_code=403, detail="memory_workspace_not_available") from exc


__all__ = ["require_private_memory_workspace_http"]
