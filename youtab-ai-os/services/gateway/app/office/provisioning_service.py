"""Transactional private-workspace provisioning governed by ADR-0039.

The service composes with user creation: it flushes, but never commits or
rolls back, so the user, private authority, audit event, and outbox message
have one fate.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from app.db.user_models import AuthAuditLog, User
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .enums import AuthorityEventKind, MembershipRole, WorkspaceKind
from .models import (
    WorkspaceAuthorityEventRecord,
    WorkspaceMembershipRecord,
    WorkspaceOutboxRecord,
    WorkspaceRecord,
)

_ID_NAMESPACE = uuid.UUID("c101a1f6-612d-4d82-a48c-f8cb109bef13")


class PrivateWorkspaceProvisioningError(RuntimeError):
    """The user's existing private authority is absent or contradictory."""


@dataclass(frozen=True, slots=True)
class ProvisionedPrivateWorkspace:
    workspace: WorkspaceRecord
    membership: WorkspaceMembershipRecord
    created: bool


def provision_private_workspace(
    db: Session,
    *,
    user: User,
    source: str,
    actor_user_id: str | None = None,
    correlation_ref: str | None = None,
    now: datetime | None = None,
) -> ProvisionedPrivateWorkspace:
    """Ensure one canonical, non-shareable private workspace for ``user``.

    The user row is locked before inspecting authority state. This serializes
    retries for an existing account; uniqueness constraints remain the final
    race guard. A complete prior result is returned, while partial or
    contradictory authority fails closed instead of being silently repaired.
    """

    source = _bounded(source, "source")
    if not user.id or not user.org_id or not user.active:
        raise PrivateWorkspaceProvisioningError("active_user_required")

    db.flush()
    locked_user = db.scalar(select(User).where(User.id == user.id).with_for_update())
    if locked_user is None or locked_user.org_id != user.org_id or not locked_user.active:
        raise PrivateWorkspaceProvisioningError("active_user_required")

    existing = db.scalar(
        select(WorkspaceRecord)
        .where(WorkspaceRecord.private_owner_user_id == user.id)
        .with_for_update()
    )
    if existing is not None:
        membership = _validate_existing(db, user=locked_user, workspace=existing)
        return ProvisionedPrivateWorkspace(existing, membership, False)

    current_time = now or datetime.now(UTC)
    workspace_id = _stable_id("private-workspace", user.id)
    membership_id = _stable_id("private-membership", user.id)
    event_id = _stable_id("private-workspace-event", user.id)
    outbox_id = _stable_id("private-workspace-outbox", user.id)
    correlation = _safe_correlation(source, user.id, correlation_ref)

    workspace = WorkspaceRecord(
        id=workspace_id,
        tenant_id=user.org_id,
        kind=WorkspaceKind.PRIVATE.value,
        state="active",
        display_name="Private workspace",
        private_owner_user_id=user.id,
        organization_id=None,
        version=1,
        authority_epoch=1,
        created_by_user_id=user.id,
        created_at=current_time,
        updated_at=current_time,
    )
    membership = WorkspaceMembershipRecord(
        id=membership_id,
        tenant_id=user.org_id,
        workspace_id=workspace_id,
        user_id=user.id,
        generation=1,
        role=MembershipRole.OWNER.value,
        state="active",
        authorization_version=1,
        granted_by_user_id=user.id,
        accepted_invitation_id=None,
        activated_at=current_time,
        created_at=current_time,
        updated_at=current_time,
    )
    event = WorkspaceAuthorityEventRecord(
        id=event_id,
        event_kind=AuthorityEventKind.WORKSPACE_CREATED.value,
        occurred_at=current_time,
        tenant_id=user.org_id,
        workspace_id=workspace_id,
        actor_user_id=actor_user_id or user.id,
        subject_user_id=user.id,
        membership_id=membership_id,
        invitation_id=None,
        authorization_version=1,
        workspace_epoch=1,
        correlation_ref=correlation,
    )
    # These models deliberately do not expose ORM relationships.  Flush each
    # authority layer explicitly so PostgreSQL observes the same ordering as
    # the composite foreign-key graph: workspace -> membership -> event ->
    # outbox.  A single final flush is not sufficient because SQLAlchemy has no
    # relationship edge from which to infer that dependency order.
    db.add(workspace)
    db.flush()
    db.add(membership)
    db.flush()
    db.add(event)
    db.flush()
    db.add_all(
        [
            WorkspaceOutboxRecord(
                id=outbox_id,
                event_id=event_id,
                topic="workspace.authority.v1",
                tenant_id=user.org_id,
                workspace_id=workspace_id,
                created_at=current_time,
                attempt_count=0,
            ),
            AuthAuditLog(
                org_id=user.org_id,
                user_id=user.id,
                actor_user_id=actor_user_id or user.id,
                kind="private_workspace_provisioned",
                payload=json.dumps(
                    {
                        "source": source,
                        "workspace_id": workspace_id,
                        "membership_id": membership_id,
                    }
                ),
            ),
        ]
    )
    db.flush()
    return ProvisionedPrivateWorkspace(workspace, membership, True)


def _validate_existing(
    db: Session, *, user: User, workspace: WorkspaceRecord
) -> WorkspaceMembershipRecord:
    if (
        workspace.tenant_id != user.org_id
        or workspace.kind != WorkspaceKind.PRIVATE.value
        or workspace.state != "active"
        or workspace.organization_id is not None
        or workspace.created_by_user_id != user.id
    ):
        raise PrivateWorkspaceProvisioningError("invalid_private_workspace")
    memberships = list(
        db.scalars(
            select(WorkspaceMembershipRecord).where(
                WorkspaceMembershipRecord.workspace_id == workspace.id,
                WorkspaceMembershipRecord.tenant_id == user.org_id,
                WorkspaceMembershipRecord.state == "active",
            )
        )
    )
    if len(memberships) != 1:
        raise PrivateWorkspaceProvisioningError("invalid_private_membership")
    membership = memberships[0]
    if (
        membership.user_id != user.id
        or membership.role != MembershipRole.OWNER.value
        or membership.generation != 1
        or membership.accepted_invitation_id is not None
    ):
        raise PrivateWorkspaceProvisioningError("invalid_private_membership")
    event_id = _stable_id("private-workspace-event", user.id)
    event = db.get(WorkspaceAuthorityEventRecord, event_id)
    outbox = db.scalar(
        select(WorkspaceOutboxRecord).where(WorkspaceOutboxRecord.event_id == event_id)
    )
    if (
        event is None
        or event.workspace_id != workspace.id
        or event.membership_id != membership.id
        or event.subject_user_id != user.id
        or event.event_kind != AuthorityEventKind.WORKSPACE_CREATED.value
        or outbox is None
        or outbox.workspace_id != workspace.id
    ):
        raise PrivateWorkspaceProvisioningError("incomplete_private_authority_evidence")
    audit_count = db.scalar(
        select(func.count())
        .select_from(AuthAuditLog)
        .where(
            AuthAuditLog.user_id == user.id,
            AuthAuditLog.kind == "private_workspace_provisioned",
        )
    )
    if audit_count != 1:
        raise PrivateWorkspaceProvisioningError("incomplete_private_authority_audit")
    return membership


def _stable_id(kind: str, user_id: str) -> str:
    return f"{kind}_{uuid.uuid5(_ID_NAMESPACE, f'{kind}:{user_id}').hex}"


def _safe_correlation(source: str, user_id: str, supplied: object | None) -> str:
    """Derive bounded canonical evidence without retaining client input."""

    if supplied is None:
        material = f"default\0{source}\0{user_id}".encode()
    elif isinstance(supplied, str):
        material = f"supplied\0{source}\0{user_id}\0{supplied}".encode("utf-8", "surrogatepass")
    else:
        material = (
            f"non-string\0{source}\0{user_id}\0{type(supplied).__module__}."
            f"{type(supplied).__qualname__}"
        ).encode()
    return f"correlation:provision:{hashlib.sha256(material).hexdigest()}"


def _bounded(value: str, field: str) -> str:
    normalized = value.strip() if isinstance(value, str) else ""
    if not normalized or len(normalized) > 128:
        raise PrivateWorkspaceProvisioningError(f"invalid_{field}")
    return normalized


__all__ = [
    "PrivateWorkspaceProvisioningError",
    "ProvisionedPrivateWorkspace",
    "provision_private_workspace",
]
