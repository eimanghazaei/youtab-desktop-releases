"""Transactional and adversarial tests for Workspace membership lifecycle."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest
from app.db.database import Base
from app.db.org_models import Organization
from app.db.user_models import User
from app.office.enums import MembershipRole, WorkspaceCapability, WorkspaceKind
from app.office.errors import WorkspaceAccessDeniedError
from app.office.membership_service import (
    WorkspaceStepUpProof,
    accept_workspace_invitation,
    change_workspace_membership_role,
    create_workspace_invitation,
    revoke_workspace_invitation,
    revoke_workspace_membership,
    transfer_workspace_ownership,
)
from app.office.models import (
    OrganizationWorkspaceAuthorityRecord,
    WorkspaceAuthorityEventRecord,
    WorkspaceInvitationRecord,
    WorkspaceMembershipRecord,
    WorkspaceOutboxRecord,
    WorkspaceRecord,
)
from app.office.scope import WorkspaceScope
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session


@pytest.fixture()
def db() -> Session:
    database_url = os.environ.get("OFFICE_TEST_DATABASE_URL")
    engine = create_engine(database_url or "sqlite:///:memory:")
    if database_url is None:
        Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


def _user(db: Session, user_id: str, tenant_id: str, email: str) -> User:
    user = User(
        id=user_id,
        org_id=tenant_id,
        username=user_id,
        hashed_password="not-a-real-secret",
        email=email,
        email_verified=True,
        active=True,
        locked=False,
    )
    db.add(user)
    db.flush()
    return user


def _organization_workspace(db: Session) -> tuple[WorkspaceScope, User, User, User]:
    tenant = "tenant-a"
    owner = _user(db, "owner", tenant, "owner@example.test")
    member = _user(db, "member", tenant, "member@example.test")
    other = _user(db, "other", tenant, "other@example.test")
    db.add(Organization(id=tenant, name="Tenant A", plan="free", active=True))
    db.flush()
    db.add(
        OrganizationWorkspaceAuthorityRecord(
            id="authority-a",
            tenant_id=tenant,
            organization_id=tenant,
            state="verified_active",
            verification_provenance_ref="verification:test",
            policy_version=1,
            entitlement_version=1,
            security_posture_satisfied=True,
            verification_valid_until=datetime.now(UTC) + timedelta(days=1),
            authority_epoch=1,
            reconciliation_state="satisfied",
            verified_by_user_id=owner.id,
        )
    )
    db.flush()
    workspace = WorkspaceRecord(
        id="workspace-a",
        tenant_id=tenant,
        kind="organization",
        state="active",
        display_name="Team",
        organization_id=tenant,
        version=1,
        authority_epoch=1,
        created_by_user_id=owner.id,
    )
    db.add(workspace)
    db.flush()
    membership = WorkspaceMembershipRecord(
        id="membership-owner",
        tenant_id=tenant,
        workspace_id=workspace.id,
        user_id=owner.id,
        generation=1,
        role="owner",
        state="active",
        authorization_version=1,
        granted_by_user_id=owner.id,
        activated_at=datetime.now(UTC),
    )
    db.add(membership)
    db.flush()
    scope = WorkspaceScope(
        tenant_id=tenant,
        workspace_id=workspace.id,
        user_id=owner.id,
        membership_id=membership.id,
        membership_generation=1,
        authorization_version=1,
        workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset(WorkspaceCapability),
    )
    return scope, owner, member, other


def _step_up(scope: WorkspaceScope, *, version: int | None = None) -> WorkspaceStepUpProof:
    return WorkspaceStepUpProof(
        user_id=scope.user_id,
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        membership_id=scope.membership_id,
        authorization_version=version or scope.authorization_version,
        valid_until=datetime.now(UTC) + timedelta(minutes=5),
        phishing_resistant=True,
    )


def _invite(db: Session, scope: WorkspaceScope, target: User):
    return create_workspace_invitation(
        db,
        actor_scope=scope,
        target_user_id=target.id,
        target_email=target.email,
        offered_role=MembershipRole.MEMBER,
        policy_version=1,
        step_up=_step_up(scope),
        correlation_ref="correlation:test-create",
    )


def test_invitation_acceptance_is_single_use_and_transactionally_evidenced(db: Session) -> None:
    scope, _, target, _ = _organization_workspace(db)
    created = _invite(db, scope, target)
    membership = accept_workspace_invitation(
        db,
        authenticated_user_id=target.id,
        invitation_secret=created.secret,
        correlation_ref="correlation:test-accept",
    )
    assert membership.generation == 1
    assert membership.role == "member"
    assert db.scalar(select(func.count()).select_from(WorkspaceAuthorityEventRecord)) == 2
    assert db.scalar(select(func.count()).select_from(WorkspaceOutboxRecord)) == 2
    with pytest.raises(WorkspaceAccessDeniedError, match="invitation_unavailable"):
        accept_workspace_invitation(
            db,
            authenticated_user_id=target.id,
            invitation_secret=created.secret,
            correlation_ref="correlation:test-replay",
        )


def test_wrong_user_stale_step_up_and_raw_locator_never_grant_membership(db: Session) -> None:
    scope, _, target, other = _organization_workspace(db)
    with pytest.raises(WorkspaceAccessDeniedError, match="step_up_required"):
        create_workspace_invitation(
            db,
            actor_scope=scope,
            target_user_id=target.id,
            target_email=target.email,
            offered_role=MembershipRole.MEMBER,
            policy_version=1,
            step_up=_step_up(scope, version=99),
            correlation_ref="correlation:stale",
        )
    created = _invite(db, scope, target)
    with pytest.raises(WorkspaceAccessDeniedError, match="invitation_unavailable"):
        accept_workspace_invitation(
            db,
            authenticated_user_id=other.id,
            invitation_secret=created.secret,
            correlation_ref="correlation:wrong-user",
        )


def test_only_one_live_invitation_exists_per_workspace_target(db: Session) -> None:
    scope, _, target, _ = _organization_workspace(db)
    _invite(db, scope, target)
    with pytest.raises(WorkspaceAccessDeniedError, match="invitation_unavailable"):
        _invite(db, scope, target)


def test_revoked_invitation_cannot_be_accepted(db: Session) -> None:
    scope, _, target, _ = _organization_workspace(db)
    created = _invite(db, scope, target)
    revoke_workspace_invitation(
        db,
        actor_scope=scope,
        invitation_id=created.invitation_id,
        step_up=_step_up(scope),
        correlation_ref="correlation:revoke-invite",
    )
    with pytest.raises(WorkspaceAccessDeniedError, match="invitation_unavailable"):
        accept_workspace_invitation(
            db,
            authenticated_user_id=target.id,
            invitation_secret=created.secret,
            correlation_ref="correlation:accept-revoked",
        )


def test_expired_org_authority_blocks_creation_and_acceptance(db: Session) -> None:
    scope, _, target, _ = _organization_workspace(db)
    created = _invite(db, scope, target)
    authority = db.get(OrganizationWorkspaceAuthorityRecord, "authority-a")
    authority.verification_valid_until = datetime.now(UTC) - timedelta(seconds=1)
    db.flush()
    with pytest.raises(WorkspaceAccessDeniedError, match="invitation_unavailable"):
        accept_workspace_invitation(
            db,
            authenticated_user_id=target.id,
            invitation_secret=created.secret,
            correlation_ref="correlation:expired-authority",
        )
    with pytest.raises(WorkspaceAccessDeniedError, match="invitation_unavailable"):
        _invite(db, scope, target)


def test_raw_invitation_secret_never_enters_persistence_or_evidence(db: Session) -> None:
    scope, _, target, _ = _organization_workspace(db)
    created = _invite(db, scope, target)
    invitation = db.get(WorkspaceInvitationRecord, created.invitation_id)
    assert invitation.verifier_digest != created.secret
    assert created.secret not in repr(invitation.__dict__)
    assert all(
        created.secret not in event.correlation_ref
        for event in db.scalars(select(WorkspaceAuthorityEventRecord))
    )


def test_role_change_revoke_and_reinvite_create_a_new_generation(db: Session) -> None:
    scope, _, target, _ = _organization_workspace(db)
    first = _invite(db, scope, target)
    membership = accept_workspace_invitation(
        db,
        authenticated_user_id=target.id,
        invitation_secret=first.secret,
        correlation_ref="correlation:first-accept",
    )
    current_scope = scope.model_copy(update={"workspace_epoch": 2})
    change_workspace_membership_role(
        db,
        actor_scope=current_scope,
        target_membership_id=membership.id,
        new_role=MembershipRole.AUDITOR,
        expected_authorization_version=1,
        step_up=_step_up(current_scope),
        correlation_ref="correlation:role",
    )
    current_scope = scope.model_copy(update={"workspace_epoch": 3})
    revoke_workspace_membership(
        db,
        actor_scope=current_scope,
        target_membership_id=membership.id,
        expected_authorization_version=2,
        reason="access no longer required",
        step_up=_step_up(current_scope),
        correlation_ref="correlation:revoke-member",
    )
    current_scope = scope.model_copy(update={"workspace_epoch": 4})
    second = _invite(db, current_scope, target)
    replacement = accept_workspace_invitation(
        db,
        authenticated_user_id=target.id,
        invitation_secret=second.secret,
        correlation_ref="correlation:second-accept",
    )
    assert replacement.generation == 2
    assert replacement.id != membership.id


def test_ownership_transfer_is_atomic_and_old_owner_becomes_admin(db: Session) -> None:
    scope, _, target, _ = _organization_workspace(db)
    created = create_workspace_invitation(
        db,
        actor_scope=scope,
        target_user_id=target.id,
        target_email=target.email,
        offered_role=MembershipRole.ADMIN,
        policy_version=1,
        step_up=_step_up(scope),
        correlation_ref="correlation:create-admin",
    )
    target_membership = accept_workspace_invitation(
        db,
        authenticated_user_id=target.id,
        invitation_secret=created.secret,
        correlation_ref="correlation:accept-admin",
    )
    current_scope = scope.model_copy(update={"workspace_epoch": 2})
    target_scope = WorkspaceScope(
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        user_id=target.id,
        membership_id=target_membership.id,
        membership_generation=1,
        authorization_version=1,
        workspace_epoch=2,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.VIEW_METADATA}),
    )
    transfer_workspace_ownership(
        db,
        actor_scope=current_scope,
        target_scope=target_scope,
        target_membership_id=target_membership.id,
        expected_target_authorization_version=1,
        step_up=_step_up(current_scope),
        target_step_up=_step_up(target_scope),
        correlation_ref="correlation:transfer",
    )
    owner = db.get(WorkspaceMembershipRecord, scope.membership_id)
    assert owner.role == "admin"
    assert target_membership.role == "owner"


def test_private_workspace_cannot_invite_even_with_forged_team_capabilities(db: Session) -> None:
    owner = _user(db, "private-owner", "tenant-p", "private@example.test")
    target = _user(db, "private-target", "tenant-p", "target@example.test")
    workspace = WorkspaceRecord(
        id="private-workspace",
        tenant_id=owner.org_id,
        kind="private",
        state="active",
        display_name="Private",
        private_owner_user_id=owner.id,
        version=1,
        authority_epoch=1,
        created_by_user_id=owner.id,
    )
    db.add(workspace)
    db.flush()
    membership = WorkspaceMembershipRecord(
        id="private-membership",
        tenant_id=owner.org_id,
        workspace_id=workspace.id,
        user_id=owner.id,
        generation=1,
        role="owner",
        state="active",
        authorization_version=1,
        granted_by_user_id=owner.id,
        activated_at=datetime.now(UTC),
    )
    db.add(membership)
    db.flush()
    forged_scope = WorkspaceScope.model_construct(
        tenant_id=owner.org_id,
        workspace_id=workspace.id,
        user_id=owner.id,
        membership_id=membership.id,
        membership_generation=1,
        authorization_version=1,
        workspace_epoch=1,
        workspace_kind=WorkspaceKind.PRIVATE,
        capabilities=frozenset({WorkspaceCapability.MANAGE_INVITATIONS}),
    )
    with pytest.raises(WorkspaceAccessDeniedError, match="invitation_unavailable"):
        _invite(db, forged_scope, target)


def test_no_service_operation_commits_the_callers_transaction(db: Session) -> None:
    scope, _, target, _ = _organization_workspace(db)
    _invite(db, scope, target)
    assert db.in_transaction()
    assert db.scalar(select(func.count()).select_from(WorkspaceInvitationRecord)) == 1
