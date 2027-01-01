"""Security proofs for the database-fresh Workspace Authority resolver."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.db.database import Base
from app.db.org_models import Organization
from app.db.user_models import User
from app.office.authorization import WorkspacePolicySnapshot, resolve_workspace_scope
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.errors import WorkspaceAccessDeniedError
from app.office.models import (
    OrganizationWorkspaceAuthorityRecord,
    WorkspaceMembershipRecord,
    WorkspaceRecord,
)
from sqlalchemy import create_engine
from sqlalchemy.orm import Session


@pytest.fixture()
def db() -> Session:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[
        Organization.__table__, User.__table__,
        OrganizationWorkspaceAuthorityRecord.__table__, WorkspaceRecord.__table__,
        WorkspaceMembershipRecord.__table__,
    ])
    with Session(engine) as session:
        yield session


def _user(db: Session, user_id: str, tenant_id: str, *, active: bool = True) -> User:
    user = User(
        id=user_id,
        org_id=tenant_id,
        username=user_id,
        hashed_password="not-a-real-secret",
        active=active,
    )
    db.add(user)
    db.flush()
    return user


def _policy(*capabilities: WorkspaceCapability) -> WorkspacePolicySnapshot:
    grants = frozenset(capabilities)
    return WorkspacePolicySnapshot(
        tenant_policy=grants,
        workspace_policy=grants,
        entitlement=grants,
    )


def _private(db: Session, user: User, *, workspace_id: str = "ws-private") -> None:
    db.add(
        WorkspaceRecord(
            id=workspace_id,
            tenant_id=user.org_id,
            kind="private",
            state="active",
            display_name="Private",
            private_owner_user_id=user.id,
            version=1,
            authority_epoch=1,
            created_by_user_id=user.id,
        )
    )
    db.flush()
    db.add(
        WorkspaceMembershipRecord(
            id=f"membership-{user.id}",
            tenant_id=user.org_id,
            workspace_id=workspace_id,
            user_id=user.id,
            generation=1,
            role="owner",
            state="active",
            authorization_version=1,
            granted_by_user_id=user.id,
            activated_at=datetime.now(UTC),
        )
    )
    db.flush()


def test_default_resolution_returns_only_the_users_private_workspace(db: Session) -> None:
    user = _user(db, "user-a", "tenant-a")
    _private(db, user)

    scope = resolve_workspace_scope(
        db,
        principal_user_id=user.id,
        policy=_policy(*WorkspaceCapability),
    )

    assert scope.workspace_kind is WorkspaceKind.PRIVATE
    assert scope.user_id == user.id
    assert WorkspaceCapability.READ_CONTENT in scope.capabilities
    assert WorkspaceCapability.MANAGE_MEMBERS not in scope.capabilities
    assert WorkspaceCapability.MANAGE_INVITATIONS not in scope.capabilities


def test_locator_never_grants_cross_tenant_or_same_tenant_nonmember_access(db: Session) -> None:
    owner = _user(db, "owner", "tenant-a")
    same_tenant = _user(db, "same-tenant", "tenant-a")
    other_tenant = _user(db, "other-tenant", "tenant-b")
    _private(db, owner)

    for principal in (same_tenant, other_tenant):
        with pytest.raises(WorkspaceAccessDeniedError, match="workspace_not_found"):
            resolve_workspace_scope(
                db,
                principal_user_id=principal.id,
                workspace_locator="ws-private",
                policy=_policy(*WorkspaceCapability),
            )


def test_inactive_user_and_required_capability_fail_with_the_same_safe_error(db: Session) -> None:
    user = _user(db, "inactive", "tenant-a", active=False)
    _private(db, user)
    with pytest.raises(WorkspaceAccessDeniedError, match="workspace_not_found"):
        resolve_workspace_scope(db, principal_user_id=user.id, policy=_policy())

    user.active = True
    db.flush()
    with pytest.raises(WorkspaceAccessDeniedError, match="workspace_not_found"):
        resolve_workspace_scope(
            db,
            principal_user_id=user.id,
            policy=_policy(WorkspaceCapability.VIEW_METADATA),
            required_capability=WorkspaceCapability.WRITE_CONTENT,
        )


def test_membership_without_explicit_policy_never_grants_business_read(db: Session) -> None:
    user = _user(db, "member-only", "tenant-a")
    _private(db, user)

    with pytest.raises(WorkspaceAccessDeniedError, match="workspace_not_found"):
        resolve_workspace_scope(
            db,
            principal_user_id=user.id,
            workspace_locator="ws-private",
            policy=_policy(),
            required_capability=WorkspaceCapability.READ_CONTENT,
        )


def test_explicit_deny_wins_over_every_positive_grant(db: Session) -> None:
    user = _user(db, "user-a", "tenant-a")
    _private(db, user)
    grants = frozenset(WorkspaceCapability)
    policy = WorkspacePolicySnapshot(
        tenant_policy=grants,
        workspace_policy=grants,
        entitlement=grants,
        explicit_denies=frozenset({WorkspaceCapability.READ_CONTENT}),
    )

    scope = resolve_workspace_scope(db, principal_user_id=user.id, policy=policy)
    assert WorkspaceCapability.READ_CONTENT not in scope.capabilities


def test_organization_scope_requires_current_verified_authority(db: Session) -> None:
    tenant = "tenant-a"
    user = _user(db, "owner", tenant)
    db.add(Organization(id=tenant, name="Tenant A", plan="free", active=True))
    db.flush()
    authority = OrganizationWorkspaceAuthorityRecord(
        id="authority-a",
        tenant_id=tenant,
        organization_id=tenant,
        state="verified_active",
        verification_provenance_ref="verification:test",
        policy_version=1,
        entitlement_version=1,
        security_posture_satisfied=True,
        verification_valid_until=datetime.now(UTC) + timedelta(hours=1),
        authority_epoch=1,
        reconciliation_state="satisfied",
        verified_by_user_id=user.id,
    )
    db.add(authority)
    db.flush()
    db.add(
        WorkspaceRecord(
            id="ws-org",
            tenant_id=tenant,
            kind="organization",
            state="active",
            display_name="Team",
            organization_id=tenant,
            version=1,
            authority_epoch=1,
            created_by_user_id=user.id,
        )
    )
    db.flush()
    db.add(
        WorkspaceMembershipRecord(
            id="membership-owner",
            tenant_id=tenant,
            workspace_id="ws-org",
            user_id=user.id,
            generation=1,
            role="owner",
            state="active",
            authorization_version=1,
            granted_by_user_id=user.id,
            activated_at=datetime.now(UTC),
        )
    )
    db.flush()

    scope = resolve_workspace_scope(
        db,
        principal_user_id=user.id,
        workspace_locator="ws-org",
        policy=_policy(*WorkspaceCapability),
    )
    assert scope.workspace_kind is WorkspaceKind.ORGANIZATION

    authority.verification_valid_until = datetime.now(UTC) - timedelta(seconds=1)
    db.flush()
    with pytest.raises(WorkspaceAccessDeniedError, match="workspace_not_found"):
        resolve_workspace_scope(
            db,
            principal_user_id=user.id,
            workspace_locator="ws-org",
            policy=_policy(*WorkspaceCapability),
        )
