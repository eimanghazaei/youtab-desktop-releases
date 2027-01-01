"""Current private-workspace authority for personal Memory operations.

The public and Brain surfaces provide only an authenticated user id.  Tenant,
workspace, membership and freshness coordinates are always read from the
database.  Admission returns a snapshot; every store transaction that reads or
mutates Memory revalidates that snapshot while holding row locks.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import Any

from app.db.database import SessionLocal
from app.memory.authority import MemoryAuthorityValidationError
from app.office.capabilities import capabilities_for_role
from app.office.enums import MembershipRole, WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope
from sqlalchemy import select
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

_PRIVATE_FORBIDDEN = frozenset(
    {
        WorkspaceCapability.MANAGE_MEMBERS,
        WorkspaceCapability.MANAGE_INVITATIONS,
        WorkspaceCapability.TRANSFER_OWNERSHIP,
    }
)


class MemoryWorkspaceAuthorityDeniedError(MemoryAuthorityValidationError):
    """No current exact private-workspace authority admits the operation."""


class MemoryWorkspaceAuthorityUnavailableError(RuntimeError):
    """The authority store could not establish a safe answer."""


def _required(values: Iterable[WorkspaceCapability]) -> frozenset[WorkspaceCapability]:
    required = frozenset(values)
    if not required or not required <= {
        WorkspaceCapability.READ_CONTENT,
        WorkspaceCapability.WRITE_CONTENT,
    }:
        raise ValueError("personal Memory requires explicit content capabilities")
    return required


def _private_capabilities(role: MembershipRole) -> frozenset[WorkspaceCapability]:
    return capabilities_for_role(role) - _PRIVATE_FORBIDDEN


def _scope_from_row(
    user: Any,
    workspace: Any,
    membership: Any,
    *,
    required: frozenset[WorkspaceCapability],
) -> WorkspaceScope:
    try:
        role = MembershipRole(membership.role)
    except ValueError as exc:
        raise MemoryWorkspaceAuthorityDeniedError("memory_workspace_not_available") from exc
    capabilities = _private_capabilities(role)
    if (
        not user.active
        or user.locked
        or workspace.kind != WorkspaceKind.PRIVATE.value
        or workspace.state != "active"
        or workspace.tenant_id != user.org_id
        or workspace.private_owner_user_id != user.id
        or membership.tenant_id != user.org_id
        or membership.workspace_id != workspace.id
        or membership.user_id != user.id
        or membership.role != MembershipRole.OWNER.value
        or membership.state != "active"
        or not required <= capabilities
    ):
        raise MemoryWorkspaceAuthorityDeniedError("memory_workspace_not_available")
    return WorkspaceScope(
        tenant_id=user.org_id,
        workspace_id=workspace.id,
        user_id=user.id,
        membership_id=membership.id,
        membership_generation=membership.generation,
        authorization_version=membership.authorization_version,
        workspace_epoch=workspace.authority_epoch,
        workspace_kind=WorkspaceKind.PRIVATE,
        capabilities=capabilities,
    )


def resolve_private_memory_workspace(
    *,
    principal_user_id: str,
    required_capabilities: Iterable[WorkspaceCapability],
    session_factory: Callable[[], Session] = SessionLocal,
) -> WorkspaceScope:
    """Resolve one canonical private workspace from server-owned identity."""

    required = _required(required_capabilities)
    try:
        from app.db.user_models import User
        from app.office.models import WorkspaceMembershipRecord, WorkspaceRecord

        with session_factory() as db:
            rows = db.execute(
                select(User, WorkspaceRecord, WorkspaceMembershipRecord)
                .join(
                    WorkspaceRecord,
                    (WorkspaceRecord.tenant_id == User.org_id)
                    & (WorkspaceRecord.private_owner_user_id == User.id),
                )
                .join(
                    WorkspaceMembershipRecord,
                    (WorkspaceMembershipRecord.workspace_id == WorkspaceRecord.id)
                    & (WorkspaceMembershipRecord.tenant_id == WorkspaceRecord.tenant_id)
                    & (WorkspaceMembershipRecord.user_id == User.id),
                )
                .where(User.id == principal_user_id)
                .limit(2)
            ).all()
    except Exception as exc:
        log.exception("private Memory workspace resolution failed closed")
        raise MemoryWorkspaceAuthorityUnavailableError(
            "memory_workspace_authority_unavailable"
        ) from exc
    if len(rows) != 1:
        raise MemoryWorkspaceAuthorityDeniedError("memory_workspace_not_available")
    return _scope_from_row(*rows[0], required=required)


def revalidate_private_memory_workspace(
    db: Session,
    *,
    snapshot: WorkspaceScope,
    required_capabilities: Iterable[WorkspaceCapability],
) -> None:
    """Lock and compare the exact snapshot in the Memory effect transaction."""

    required = _required(required_capabilities)
    from app.db.user_models import User
    from app.office.models import WorkspaceMembershipRecord, WorkspaceRecord

    if snapshot.workspace_kind is not WorkspaceKind.PRIVATE:
        raise MemoryWorkspaceAuthorityDeniedError("memory_workspace_not_available")
    rows = db.execute(
        select(User, WorkspaceRecord, WorkspaceMembershipRecord)
        .join(
            WorkspaceRecord,
            (WorkspaceRecord.tenant_id == User.org_id)
            & (WorkspaceRecord.id == snapshot.workspace_id),
        )
        .join(
            WorkspaceMembershipRecord,
            (WorkspaceMembershipRecord.workspace_id == WorkspaceRecord.id)
            & (WorkspaceMembershipRecord.tenant_id == WorkspaceRecord.tenant_id)
            & (WorkspaceMembershipRecord.id == snapshot.membership_id),
        )
        .where(
            User.id == snapshot.user_id,
            User.org_id == snapshot.tenant_id,
        )
        .with_for_update()
        .limit(2)
    ).all()
    if len(rows) != 1:
        raise MemoryWorkspaceAuthorityDeniedError("memory_workspace_not_available")
    current = _scope_from_row(*rows[0], required=required)
    if current != snapshot:
        raise MemoryWorkspaceAuthorityDeniedError("memory_workspace_not_current")


__all__ = [
    "MemoryWorkspaceAuthorityDeniedError",
    "MemoryWorkspaceAuthorityUnavailableError",
    "resolve_private_memory_workspace",
    "revalidate_private_memory_workspace",
]
