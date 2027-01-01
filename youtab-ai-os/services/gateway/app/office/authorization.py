"""Database-fresh, deny-by-default Workspace Authority resolution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import cast

from app.commerce.canonical import PRODUCT_ID
from app.db.cognitive_models import CognitiveLayerFlag
from app.db.org_models import Organization
from app.db.user_models import User
from app.entitlements.resolver import UsageGovernanceUnavailable, resolve_effective_package
from app.usage.contracts import Workload
from sqlalchemy import select
from sqlalchemy.orm import Session

from .capabilities import effective_capabilities
from .enums import (
    MembershipRole,
    WorkspaceCapability,
    WorkspaceKind,
)
from .errors import WorkspaceAccessDeniedError
from .models import (
    OrganizationWorkspaceAuthorityRecord,
    WorkspaceMembershipRecord,
    WorkspaceRecord,
)
from .scope import WorkspaceScope

_TEAMWORK_CAPABILITIES = frozenset(
    {
        WorkspaceCapability.MANAGE_MEMBERS,
        WorkspaceCapability.MANAGE_INVITATIONS,
        WorkspaceCapability.TRANSFER_OWNERSHIP,
    }
)


@dataclass(frozen=True, slots=True)
class WorkspacePolicySnapshot:
    """Server-derived authorization inputs; absence of any grant denies it."""

    tenant_policy: frozenset[WorkspaceCapability]
    workspace_policy: frozenset[WorkspaceCapability]
    entitlement: frozenset[WorkspaceCapability]
    explicit_denies: frozenset[WorkspaceCapability] = frozenset()


def resolve_workspace_scope(
    db: Session,
    *,
    principal_user_id: str,
    policy: WorkspacePolicySnapshot,
    workspace_locator: str | None = None,
    required_capability: WorkspaceCapability | None = None,
    evaluated_at: datetime | None = None,
) -> WorkspaceScope:
    """Resolve current authority without trusting tenant, role, or scope claims from a caller."""

    user = db.scalar(
        select(User).where(User.id == principal_user_id).execution_options(populate_existing=True)
    )
    if user is None or not user.active or user.locked:
        raise WorkspaceAccessDeniedError("workspace_not_found")

    statement = (
        select(WorkspaceRecord, WorkspaceMembershipRecord)
        .join(
            WorkspaceMembershipRecord,
            (WorkspaceMembershipRecord.workspace_id == WorkspaceRecord.id)
            & (WorkspaceMembershipRecord.tenant_id == WorkspaceRecord.tenant_id),
        )
        .where(
            WorkspaceRecord.tenant_id == user.org_id,
            WorkspaceRecord.state == "active",
            WorkspaceMembershipRecord.user_id == user.id,
            WorkspaceMembershipRecord.state == "active",
        )
    )
    if workspace_locator is None:
        statement = statement.where(
            WorkspaceRecord.kind == WorkspaceKind.PRIVATE.value,
            WorkspaceRecord.private_owner_user_id == user.id,
            WorkspaceMembershipRecord.role == MembershipRole.OWNER.value,
        )
    else:
        statement = statement.where(WorkspaceRecord.id == workspace_locator)

    rows = db.execute(statement.limit(2).execution_options(populate_existing=True)).all()
    if len(rows) != 1:
        raise WorkspaceAccessDeniedError("workspace_not_found")
    workspace, membership = rows[0]

    try:
        workspace_kind = WorkspaceKind(workspace.kind)
        role = MembershipRole(membership.role)
    except ValueError as exc:
        raise WorkspaceAccessDeniedError("workspace_not_found") from exc

    if workspace_kind is WorkspaceKind.PRIVATE:
        if (
            workspace.private_owner_user_id != user.id
            or role is not MembershipRole.OWNER
            or membership.user_id != user.id
        ):
            raise WorkspaceAccessDeniedError("workspace_not_found")
    else:
        _require_current_organization_authority(
            db,
            workspace=workspace,
            evaluated_at=evaluated_at or datetime.now(UTC),
        )

    capabilities = effective_capabilities(
        role=role,
        tenant_policy=policy.tenant_policy,
        workspace_policy=policy.workspace_policy,
        entitlement=policy.entitlement,
        explicit_denies=policy.explicit_denies,
    )
    if workspace_kind is WorkspaceKind.PRIVATE:
        capabilities -= _TEAMWORK_CAPABILITIES
    if required_capability is not None and required_capability not in capabilities:
        raise WorkspaceAccessDeniedError("workspace_not_found")

    return WorkspaceScope(
        tenant_id=cast(str, user.org_id),
        workspace_id=workspace.id,
        user_id=cast(str, user.id),
        membership_id=membership.id,
        membership_generation=membership.generation,
        authorization_version=membership.authorization_version,
        workspace_epoch=workspace.authority_epoch,
        workspace_kind=workspace_kind,
        capabilities=capabilities,
    )


def resolve_business_read_scope(
    db: Session, *, principal_user_id: str, workspace_locator: str
) -> WorkspaceScope:
    """Grant only an explicit, current organization business read; absence denies."""
    return _resolve_business_scope(
        db, principal_user_id=principal_user_id, workspace_locator=workspace_locator,
        capability=WorkspaceCapability.READ_CONTENT, require_enabled=True,
    )


def resolve_business_policy_scope(
    db: Session, *, principal_user_id: str, workspace_locator: str
) -> WorkspaceScope:
    """Resolve the same owned entitlement before an owner changes read policy."""
    return _resolve_business_scope(
        db, principal_user_id=principal_user_id, workspace_locator=workspace_locator,
        capability=WorkspaceCapability.MANAGE_POLICY, require_enabled=False,
    )


def resolve_business_export_scope(db: Session, *, principal_user_id: str, workspace_locator: str) -> WorkspaceScope:
    """Existing Office authority, narrowed to creating owned result files.

    This does not authorize changing business source records or selecting a
    caller-supplied filesystem destination. Role bundles and current Office
    entitlement must independently grant WRITE_CONTENT.
    """
    return _resolve_business_scope(
        db, principal_user_id=principal_user_id, workspace_locator=workspace_locator,
        capability=WorkspaceCapability.WRITE_CONTENT, require_enabled=True,
    )


def _resolve_business_scope(
    db: Session, *, principal_user_id: str, workspace_locator: str,
    capability: WorkspaceCapability, require_enabled: bool,
) -> WorkspaceScope:

    user = db.scalar(
        select(User).where(User.id == principal_user_id).execution_options(populate_existing=True)
    )
    if user is None or not user.active or user.locked:
        raise WorkspaceAccessDeniedError("workspace_not_found")
    workspace = db.scalar(
        select(WorkspaceRecord).where(
            WorkspaceRecord.id == workspace_locator,
            WorkspaceRecord.tenant_id == user.org_id,
            WorkspaceRecord.kind == WorkspaceKind.ORGANIZATION.value,
            WorkspaceRecord.state == "active",
        ).execution_options(populate_existing=True)
    )
    if workspace is None or (require_enabled and not workspace.business_read_enabled):
        raise WorkspaceAccessDeniedError("workspace_not_found")
    authority = db.scalar(
        select(OrganizationWorkspaceAuthorityRecord).where(
            OrganizationWorkspaceAuthorityRecord.tenant_id == user.org_id,
            OrganizationWorkspaceAuthorityRecord.organization_id == workspace.organization_id,
        ).execution_options(populate_existing=True)
    )
    tenant_enabled = db.scalar(
        select(CognitiveLayerFlag.enabled).where(
            CognitiveLayerFlag.tenant_id == user.org_id,
            CognitiveLayerFlag.flag_name == "simorgh_business_read_enabled",
        )
    )
    organization_active = db.scalar(
        select(Organization.active).where(Organization.id == user.org_id)
    )
    if (
        authority is None
        or (require_enabled and workspace.business_read_policy_version != authority.policy_version)
        or not tenant_enabled
        or not organization_active
    ):
        raise WorkspaceAccessDeniedError("workspace_not_found")
    try:
        package = resolve_effective_package(
            db, billing_account_id=user.org_id, product_id=PRODUCT_ID
        )
    except UsageGovernanceUnavailable as exc:
        raise WorkspaceAccessDeniedError("workspace_not_found") from exc
    allowance = package.entitlements.allowance_for(Workload.CHAT)
    if (
        authority.entitlement_version != package.version
        or allowance is None
        or not allowance.permits_feature("office_access")
    ):
        raise WorkspaceAccessDeniedError("workspace_not_found")
    grant = frozenset({capability})
    return resolve_workspace_scope(
        db,
        principal_user_id=principal_user_id,
        workspace_locator=workspace_locator,
        policy=WorkspacePolicySnapshot(grant, grant, grant),
        required_capability=capability,
    )


def _require_current_organization_authority(
    db: Session,
    *,
    workspace: WorkspaceRecord,
    evaluated_at: datetime,
) -> None:
    authority = db.scalar(
        select(OrganizationWorkspaceAuthorityRecord).where(
            OrganizationWorkspaceAuthorityRecord.tenant_id == workspace.tenant_id,
            OrganizationWorkspaceAuthorityRecord.organization_id == workspace.organization_id,
        ).execution_options(populate_existing=True)
    )
    valid_until = authority.verification_valid_until if authority is not None else None
    if valid_until is not None and valid_until.tzinfo is None:
        valid_until = valid_until.replace(tzinfo=UTC)
    if (
        authority is None
        or authority.state != "verified_active"
        or not authority.security_posture_satisfied
        or authority.reconciliation_state != "satisfied"
        or valid_until is None
        or valid_until <= evaluated_at
    ):
        raise WorkspaceAccessDeniedError("workspace_not_found")
