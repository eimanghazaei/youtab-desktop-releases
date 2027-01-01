"""Transactional membership and invitation lifecycle governed by ADR-0039."""

# The repository's legacy SQLAlchemy models use ``Column`` rather than typed ``Mapped``
# attributes. Runtime behavior is covered by SQLite and PostgreSQL integration tests.
# mypy: disable-error-code="arg-type,assignment"

from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.db.user_models import User
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from .enums import AuthorityEventKind, MembershipRole, WorkspaceCapability, WorkspaceKind
from .errors import WorkspaceAccessDeniedError
from .models import (
    OrganizationWorkspaceAuthorityRecord,
    WorkspaceAuthorityEventRecord,
    WorkspaceInvitationRecord,
    WorkspaceMembershipRecord,
    WorkspaceOutboxRecord,
    WorkspaceRecord,
)
from .scope import WorkspaceScope

MAX_INVITATION_LIFETIME = timedelta(hours=72)


@dataclass(frozen=True, slots=True)
class WorkspaceStepUpProof:
    user_id: str
    tenant_id: str
    workspace_id: str
    membership_id: str
    authorization_version: int
    valid_until: datetime
    phishing_resistant: bool


@dataclass(frozen=True, slots=True)
class CreatedInvitation:
    invitation_id: str
    secret: str
    expires_at: datetime


def create_workspace_invitation(
    db: Session,
    *,
    actor_scope: WorkspaceScope,
    target_user_id: str,
    target_email: str,
    offered_role: MembershipRole,
    policy_version: int,
    step_up: WorkspaceStepUpProof,
    correlation_ref: str,
    lifetime: timedelta = MAX_INVITATION_LIFETIME,
    now: datetime | None = None,
) -> CreatedInvitation:
    """Stage an exact-target organization invitation and its mandatory evidence."""

    current_time = now or datetime.now(UTC)
    correlation_ref = _validated_correlation(correlation_ref)
    _require_step_up(actor_scope, step_up, current_time)
    _require_capability(actor_scope, WorkspaceCapability.MANAGE_INVITATIONS)
    if lifetime <= timedelta(0) or lifetime > MAX_INVITATION_LIFETIME or policy_version < 1:
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    workspace, actor_membership = _locked_current_actor(db, actor_scope)
    if WorkspaceKind(workspace.kind) is not WorkspaceKind.ORGANIZATION:
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    authority = _require_current_organization_authority(db, workspace, current_time)
    if authority.policy_version != policy_version:
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    actor_role = MembershipRole(actor_membership.role)
    if actor_role is MembershipRole.ADMIN and offered_role is MembershipRole.OWNER:
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    if actor_role not in {MembershipRole.OWNER, MembershipRole.ADMIN}:
        raise WorkspaceAccessDeniedError("invitation_unavailable")

    target = db.scalar(select(User).where(User.id == target_user_id).with_for_update())
    normalized_email = _normalized_email(target_email)
    if (
        target is None
        or not target.active
        or target.locked
        or not target.email_verified
        or target.org_id != actor_scope.tenant_id
        or _normalized_email(target.email or "") != normalized_email
    ):
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    _lock_invitation_target(db, actor_scope.workspace_id, target_user_id)
    if db.scalar(
        select(WorkspaceMembershipRecord.id).where(
            WorkspaceMembershipRecord.workspace_id == actor_scope.workspace_id,
            WorkspaceMembershipRecord.user_id == target_user_id,
            WorkspaceMembershipRecord.state == "active",
        )
    ):
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    if db.scalar(
        select(WorkspaceInvitationRecord.id).where(
            WorkspaceInvitationRecord.workspace_id == actor_scope.workspace_id,
            WorkspaceInvitationRecord.target_user_id == target_user_id,
            WorkspaceInvitationRecord.state == "pending",
            WorkspaceInvitationRecord.expires_at > current_time,
        )
    ):
        raise WorkspaceAccessDeniedError("invitation_unavailable")

    secret = secrets.token_urlsafe(32)
    invitation_id = _id("invite")
    invitation = WorkspaceInvitationRecord(
        id=invitation_id,
        tenant_id=actor_scope.tenant_id,
        workspace_id=actor_scope.workspace_id,
        target_user_id=target_user_id,
        target_identity_ref=f"identity:{target_user_id}",
        target_email_normalized=normalized_email,
        offered_role=offered_role.value,
        inviter_user_id=actor_scope.user_id,
        inviter_membership_id=actor_scope.membership_id,
        inviter_authorization_version=actor_scope.authorization_version,
        policy_version=policy_version,
        verifier_algorithm="sha256",
        verifier_algorithm_version=1,
        verifier_digest=_digest(secret),
        nonce_id=_id("nonce"),
        provenance_ref=f"invite:{invitation_id}",
        state="pending",
        created_at=current_time,
        expires_at=current_time + lifetime,
    )
    db.add(invitation)
    db.flush()
    _append_evidence(
        db,
        kind=AuthorityEventKind.INVITATION_CREATED,
        workspace=workspace,
        actor_user_id=actor_scope.user_id,
        subject_user_id=target_user_id,
        membership_id=actor_scope.membership_id,
        invitation_id=invitation_id,
        authorization_version=actor_scope.authorization_version,
        correlation_ref=correlation_ref,
        occurred_at=current_time,
    )
    return CreatedInvitation(invitation_id, secret, current_time + lifetime)


def accept_workspace_invitation(
    db: Session,
    *,
    authenticated_user_id: str,
    invitation_secret: str,
    correlation_ref: str,
    now: datetime | None = None,
) -> WorkspaceMembershipRecord:
    """Consume one invitation and activate exactly one new membership generation."""

    current_time = now or datetime.now(UTC)
    correlation_ref = _validated_correlation(correlation_ref)
    invitation = db.scalar(
        select(WorkspaceInvitationRecord)
        .where(WorkspaceInvitationRecord.verifier_digest == _digest(invitation_secret))
        .with_for_update()
    )
    if (
        invitation is None
        or invitation.state != "pending"
        or _aware(invitation.expires_at) <= current_time
    ):
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    target = db.scalar(select(User).where(User.id == authenticated_user_id).with_for_update())
    if (
        target is None
        or target.id != invitation.target_user_id
        or target.org_id != invitation.tenant_id
        or not target.active
        or target.locked
        or not target.email_verified
        or _normalized_email(target.email or "") != invitation.target_email_normalized
    ):
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    workspace = db.scalar(
        select(WorkspaceRecord)
        .where(
            WorkspaceRecord.id == invitation.workspace_id,
            WorkspaceRecord.tenant_id == invitation.tenant_id,
            WorkspaceRecord.kind == WorkspaceKind.ORGANIZATION.value,
            WorkspaceRecord.state == "active",
        )
        .with_for_update()
    )
    inviter = db.scalar(
        select(WorkspaceMembershipRecord).where(
            WorkspaceMembershipRecord.id == invitation.inviter_membership_id,
            WorkspaceMembershipRecord.user_id == invitation.inviter_user_id,
            WorkspaceMembershipRecord.workspace_id == invitation.workspace_id,
            WorkspaceMembershipRecord.tenant_id == invitation.tenant_id,
            WorkspaceMembershipRecord.state == "active",
            WorkspaceMembershipRecord.authorization_version
            == invitation.inviter_authorization_version,
        )
    )
    if workspace is None or inviter is None:
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    authority = _require_current_organization_authority(db, workspace, current_time)
    if authority.policy_version != invitation.policy_version:
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    inviter_role = MembershipRole(inviter.role)
    offered_role = MembershipRole(invitation.offered_role)
    if inviter_role not in {MembershipRole.OWNER, MembershipRole.ADMIN} or (
        inviter_role is MembershipRole.ADMIN and offered_role is MembershipRole.OWNER
    ):
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    if db.scalar(
        select(WorkspaceMembershipRecord.id).where(
            WorkspaceMembershipRecord.workspace_id == workspace.id,
            WorkspaceMembershipRecord.user_id == target.id,
            WorkspaceMembershipRecord.state == "active",
        )
    ):
        raise WorkspaceAccessDeniedError("invitation_unavailable")

    generation = (
        db.scalar(
            select(func.max(WorkspaceMembershipRecord.generation)).where(
                WorkspaceMembershipRecord.workspace_id == workspace.id,
                WorkspaceMembershipRecord.user_id == target.id,
            )
        )
        or 0
    ) + 1
    membership = WorkspaceMembershipRecord(
        id=_id("membership"),
        tenant_id=workspace.tenant_id,
        workspace_id=workspace.id,
        user_id=target.id,
        generation=generation,
        role=offered_role.value,
        state="active",
        authorization_version=1,
        granted_by_user_id=inviter.user_id,
        accepted_invitation_id=invitation.id,
        activated_at=current_time,
    )
    invitation.state = "accepted"
    invitation.consumed_at = current_time
    workspace.authority_epoch += 1
    db.add(membership)
    db.flush()
    _append_evidence(
        db,
        kind=AuthorityEventKind.INVITATION_ACCEPTED,
        workspace=workspace,
        actor_user_id=target.id,
        subject_user_id=target.id,
        membership_id=membership.id,
        invitation_id=invitation.id,
        authorization_version=membership.authorization_version,
        correlation_ref=correlation_ref,
        occurred_at=current_time,
    )
    return membership


def revoke_workspace_membership(
    db: Session,
    *,
    actor_scope: WorkspaceScope,
    target_membership_id: str,
    expected_authorization_version: int,
    reason: str,
    step_up: WorkspaceStepUpProof,
    correlation_ref: str,
    now: datetime | None = None,
) -> None:
    current_time = now or datetime.now(UTC)
    correlation_ref = _validated_correlation(correlation_ref)
    reason = _bounded_reason(reason)
    _require_step_up(actor_scope, step_up, current_time)
    _require_capability(actor_scope, WorkspaceCapability.MANAGE_MEMBERS)
    workspace, actor = _locked_current_actor(db, actor_scope)
    if WorkspaceKind(workspace.kind) is not WorkspaceKind.ORGANIZATION:
        raise WorkspaceAccessDeniedError("membership_unavailable")
    target = db.scalar(
        select(WorkspaceMembershipRecord)
        .where(
            WorkspaceMembershipRecord.id == target_membership_id,
            WorkspaceMembershipRecord.workspace_id == workspace.id,
            WorkspaceMembershipRecord.tenant_id == workspace.tenant_id,
            WorkspaceMembershipRecord.state == "active",
        )
        .with_for_update()
    )
    if target is None or target.authorization_version != expected_authorization_version:
        raise WorkspaceAccessDeniedError("membership_unavailable")
    if MembershipRole(actor.role) is MembershipRole.ADMIN and MembershipRole(target.role) in {
        MembershipRole.OWNER,
        MembershipRole.ADMIN,
    }:
        raise WorkspaceAccessDeniedError("membership_unavailable")
    if MembershipRole(target.role) is MembershipRole.OWNER:
        remaining_owners = db.scalar(
            select(func.count()).select_from(WorkspaceMembershipRecord).where(
                WorkspaceMembershipRecord.workspace_id == workspace.id,
                WorkspaceMembershipRecord.tenant_id == workspace.tenant_id,
                WorkspaceMembershipRecord.state == "active",
                WorkspaceMembershipRecord.role == MembershipRole.OWNER.value,
                WorkspaceMembershipRecord.id != target.id,
            )
        )
        if not remaining_owners:
            raise WorkspaceAccessDeniedError("membership_unavailable")
    target.state = "revoked"
    target.authorization_version += 1
    target.revoked_at = current_time
    target.revoked_by_user_id = actor.user_id
    target.revoked_reason = reason
    workspace.authority_epoch += 1
    db.flush()
    _append_evidence(
        db,
        kind=AuthorityEventKind.MEMBERSHIP_REVOKED,
        workspace=workspace,
        actor_user_id=actor.user_id,
        subject_user_id=target.user_id,
        membership_id=target.id,
        invitation_id=None,
        authorization_version=target.authorization_version,
        correlation_ref=correlation_ref,
        occurred_at=current_time,
    )


def revoke_workspace_invitation(
    db: Session,
    *,
    actor_scope: WorkspaceScope,
    invitation_id: str,
    step_up: WorkspaceStepUpProof,
    correlation_ref: str,
    now: datetime | None = None,
) -> None:
    current_time = now or datetime.now(UTC)
    correlation_ref = _validated_correlation(correlation_ref)
    _require_step_up(actor_scope, step_up, current_time)
    _require_capability(actor_scope, WorkspaceCapability.MANAGE_INVITATIONS)
    workspace, actor = _locked_current_actor(db, actor_scope)
    invitation = db.scalar(
        select(WorkspaceInvitationRecord)
        .where(
            WorkspaceInvitationRecord.id == invitation_id,
            WorkspaceInvitationRecord.tenant_id == workspace.tenant_id,
            WorkspaceInvitationRecord.workspace_id == workspace.id,
            WorkspaceInvitationRecord.state == "pending",
        )
        .with_for_update()
    )
    if invitation is None:
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    invitation.state = "revoked"
    invitation.revoked_at = current_time
    db.flush()
    _append_evidence(
        db,
        kind=AuthorityEventKind.INVITATION_REVOKED,
        workspace=workspace,
        actor_user_id=actor.user_id,
        subject_user_id=invitation.target_user_id,
        membership_id=actor.id,
        invitation_id=invitation.id,
        authorization_version=actor.authorization_version,
        correlation_ref=correlation_ref,
        occurred_at=current_time,
    )


def change_workspace_membership_role(
    db: Session,
    *,
    actor_scope: WorkspaceScope,
    target_membership_id: str,
    new_role: MembershipRole,
    expected_authorization_version: int,
    step_up: WorkspaceStepUpProof,
    correlation_ref: str,
    now: datetime | None = None,
) -> None:
    current_time = now or datetime.now(UTC)
    correlation_ref = _validated_correlation(correlation_ref)
    _require_step_up(actor_scope, step_up, current_time)
    _require_capability(actor_scope, WorkspaceCapability.MANAGE_MEMBERS)
    workspace, actor = _locked_current_actor(db, actor_scope)
    if WorkspaceKind(workspace.kind) is not WorkspaceKind.ORGANIZATION:
        raise WorkspaceAccessDeniedError("membership_unavailable")
    target = db.scalar(
        select(WorkspaceMembershipRecord)
        .where(
            WorkspaceMembershipRecord.id == target_membership_id,
            WorkspaceMembershipRecord.workspace_id == workspace.id,
            WorkspaceMembershipRecord.tenant_id == workspace.tenant_id,
            WorkspaceMembershipRecord.state == "active",
        )
        .with_for_update()
    )
    if target is None or target.authorization_version != expected_authorization_version:
        raise WorkspaceAccessDeniedError("membership_unavailable")
    actor_role = MembershipRole(actor.role)
    target_role = MembershipRole(target.role)
    if new_role is MembershipRole.OWNER or target_role is MembershipRole.OWNER:
        raise WorkspaceAccessDeniedError("ownership_transfer_required")
    if new_role is target_role:
        raise WorkspaceAccessDeniedError("membership_unavailable")
    if actor_role is MembershipRole.ADMIN and (
        target_role is MembershipRole.ADMIN or new_role is MembershipRole.ADMIN
    ):
        raise WorkspaceAccessDeniedError("membership_unavailable")
    if actor_role not in {MembershipRole.OWNER, MembershipRole.ADMIN}:
        raise WorkspaceAccessDeniedError("membership_unavailable")
    target.role = new_role.value
    target.authorization_version += 1
    workspace.authority_epoch += 1
    db.flush()
    _append_evidence(
        db,
        kind=AuthorityEventKind.MEMBERSHIP_ROLE_CHANGED,
        workspace=workspace,
        actor_user_id=actor.user_id,
        subject_user_id=target.user_id,
        membership_id=target.id,
        invitation_id=None,
        authorization_version=target.authorization_version,
        correlation_ref=correlation_ref,
        occurred_at=current_time,
    )


def transfer_workspace_ownership(
    db: Session,
    *,
    actor_scope: WorkspaceScope,
    target_scope: WorkspaceScope,
    target_membership_id: str,
    expected_target_authorization_version: int,
    step_up: WorkspaceStepUpProof,
    target_step_up: WorkspaceStepUpProof,
    correlation_ref: str,
    now: datetime | None = None,
) -> None:
    current_time = now or datetime.now(UTC)
    correlation_ref = _validated_correlation(correlation_ref)
    _require_step_up(actor_scope, step_up, current_time)
    _require_step_up(target_scope, target_step_up, current_time)
    _require_capability(actor_scope, WorkspaceCapability.TRANSFER_OWNERSHIP)
    workspace, actor = _locked_current_actor(db, actor_scope)
    if (
        WorkspaceKind(workspace.kind) is not WorkspaceKind.ORGANIZATION
        or MembershipRole(actor.role) is not MembershipRole.OWNER
    ):
        raise WorkspaceAccessDeniedError("membership_unavailable")
    target = db.scalar(
        select(WorkspaceMembershipRecord)
        .where(
            WorkspaceMembershipRecord.id == target_membership_id,
            WorkspaceMembershipRecord.workspace_id == workspace.id,
            WorkspaceMembershipRecord.tenant_id == workspace.tenant_id,
            WorkspaceMembershipRecord.state == "active",
        )
        .with_for_update()
    )
    if (
        target is None
        or target.id == actor.id
        or target_scope.tenant_id != actor_scope.tenant_id
        or target_scope.workspace_id != actor_scope.workspace_id
        or target_scope.membership_id != target.id
        or target_scope.user_id != target.user_id
        or target_scope.authorization_version != target.authorization_version
        or target.authorization_version != expected_target_authorization_version
    ):
        raise WorkspaceAccessDeniedError("membership_unavailable")
    # Promote first so the database last-owner guard never observes a zero-owner state.
    target.role = MembershipRole.OWNER.value
    target.authorization_version += 1
    db.flush()
    actor.role = MembershipRole.ADMIN.value
    actor.authorization_version += 1
    workspace.authority_epoch += 1
    db.flush()
    _append_evidence(
        db,
        kind=AuthorityEventKind.OWNERSHIP_TRANSFERRED,
        workspace=workspace,
        actor_user_id=actor.user_id,
        subject_user_id=target.user_id,
        membership_id=target.id,
        invitation_id=None,
        authorization_version=target.authorization_version,
        correlation_ref=correlation_ref,
        occurred_at=current_time,
    )


def set_business_read_policy(
    db: Session,
    *,
    actor_scope: WorkspaceScope,
    enabled: bool,
    expected_policy_version: int,
    step_up: WorkspaceStepUpProof,
    correlation_ref: str,
    now: datetime | None = None,
) -> None:
    """Change one Office workspace's read grant with current owner and audit evidence."""

    current_time = now or datetime.now(UTC)
    correlation_ref = _validated_correlation(correlation_ref)
    _require_step_up(actor_scope, step_up, current_time)
    _require_capability(actor_scope, WorkspaceCapability.MANAGE_POLICY)
    workspace, actor = _locked_current_actor(db, actor_scope)
    if (
        WorkspaceKind(workspace.kind) is not WorkspaceKind.ORGANIZATION
        or MembershipRole(actor.role) is not MembershipRole.OWNER
    ):
        raise WorkspaceAccessDeniedError("workspace_not_found")
    authority = _require_current_organization_authority(db, workspace, current_time)
    if authority.policy_version != expected_policy_version:
        raise WorkspaceAccessDeniedError("workspace_not_found")
    workspace.business_read_enabled = enabled
    workspace.business_read_policy_version = expected_policy_version if enabled else None
    workspace.authority_epoch += 1
    workspace.version += 1
    db.flush()
    _append_evidence(
        db,
        kind=AuthorityEventKind.POLICY_CHANGED,
        workspace=workspace,
        actor_user_id=actor_scope.user_id,
        subject_user_id=actor_scope.user_id,
        membership_id=actor_scope.membership_id,
        invitation_id=None,
        authorization_version=actor_scope.authorization_version,
        correlation_ref=correlation_ref,
        occurred_at=current_time,
    )


def _locked_current_actor(
    db: Session, scope: WorkspaceScope
) -> tuple[WorkspaceRecord, WorkspaceMembershipRecord]:
    workspace = db.scalar(
        select(WorkspaceRecord)
        .where(
            WorkspaceRecord.id == scope.workspace_id,
            WorkspaceRecord.tenant_id == scope.tenant_id,
            WorkspaceRecord.state == "active",
            WorkspaceRecord.authority_epoch == scope.workspace_epoch,
        )
        .with_for_update()
    )
    membership = db.scalar(
        select(WorkspaceMembershipRecord)
        .where(
            WorkspaceMembershipRecord.id == scope.membership_id,
            WorkspaceMembershipRecord.tenant_id == scope.tenant_id,
            WorkspaceMembershipRecord.workspace_id == scope.workspace_id,
            WorkspaceMembershipRecord.user_id == scope.user_id,
            WorkspaceMembershipRecord.generation == scope.membership_generation,
            WorkspaceMembershipRecord.authorization_version == scope.authorization_version,
            WorkspaceMembershipRecord.state == "active",
        )
        .with_for_update()
    )
    if workspace is None or membership is None:
        raise WorkspaceAccessDeniedError("workspace_not_found")
    return workspace, membership


def _require_step_up(
    scope: WorkspaceScope, proof: WorkspaceStepUpProof, current_time: datetime
) -> None:
    if (
        not proof.phishing_resistant
        or proof.valid_until <= current_time
        or proof.user_id != scope.user_id
        or proof.tenant_id != scope.tenant_id
        or proof.workspace_id != scope.workspace_id
        or proof.membership_id != scope.membership_id
        or proof.authorization_version != scope.authorization_version
    ):
        raise WorkspaceAccessDeniedError("step_up_required")


def _require_current_organization_authority(
    db: Session, workspace: WorkspaceRecord, current_time: datetime
) -> OrganizationWorkspaceAuthorityRecord:
    authority = db.scalar(
        select(OrganizationWorkspaceAuthorityRecord).where(
            OrganizationWorkspaceAuthorityRecord.tenant_id == workspace.tenant_id,
            OrganizationWorkspaceAuthorityRecord.organization_id == workspace.organization_id,
        )
    )
    if (
        authority is None
        or authority.state != "verified_active"
        or not authority.security_posture_satisfied
        or authority.reconciliation_state != "satisfied"
        or authority.verification_valid_until is None
        or _aware(authority.verification_valid_until) <= current_time
    ):
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    return authority


def _require_capability(scope: WorkspaceScope, capability: WorkspaceCapability) -> None:
    if capability not in scope.capabilities:
        raise WorkspaceAccessDeniedError("workspace_not_found")


def _lock_invitation_target(db: Session, workspace_id: str, target_user_id: str) -> None:
    """Serialize live invitations per workspace/target without a check-then-insert race."""

    if db.bind is not None and db.bind.dialect.name == "postgresql":
        db.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
            {"lock_key": f"workspace-invitation:{workspace_id}:{target_user_id}"},
        )


def _append_evidence(
    db: Session,
    *,
    kind: AuthorityEventKind,
    workspace: WorkspaceRecord,
    actor_user_id: str,
    subject_user_id: str,
    membership_id: str,
    invitation_id: str | None,
    authorization_version: int,
    correlation_ref: str,
    occurred_at: datetime,
) -> None:
    event_id = _id("event")
    db.add(
        WorkspaceAuthorityEventRecord(
            id=event_id,
            event_kind=kind.value,
            occurred_at=occurred_at,
            tenant_id=workspace.tenant_id,
            workspace_id=workspace.id,
            actor_user_id=actor_user_id,
            subject_user_id=subject_user_id,
            membership_id=membership_id,
            invitation_id=invitation_id,
            authorization_version=authorization_version,
            workspace_epoch=workspace.authority_epoch,
            correlation_ref=correlation_ref,
        )
    )
    db.add(
        WorkspaceOutboxRecord(
            id=_id("outbox"),
            event_id=event_id,
            topic="workspace.authority.v1",
            tenant_id=workspace.tenant_id,
            workspace_id=workspace.id,
            created_at=occurred_at,
            attempt_count=0,
        )
    )
    db.flush()


def _digest(secret: str) -> str:
    if not isinstance(secret, str) or len(secret) < 32 or len(secret) > 256:
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _normalized_email(value: str) -> str:
    normalized = value.strip().casefold()
    if not normalized or len(normalized) > 320 or "@" not in normalized:
        raise WorkspaceAccessDeniedError("invitation_unavailable")
    return normalized


def _bounded_reason(reason: str) -> str:
    normalized = reason.strip()
    if not normalized or len(normalized) > 256:
        raise WorkspaceAccessDeniedError("membership_unavailable")
    return normalized


def _validated_correlation(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value.startswith("correlation:")
        or len(value) > 128
        or len(value) <= len("correlation:")
    ):
        raise WorkspaceAccessDeniedError("invalid_correlation")
    return value


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


__all__ = [
    "CreatedInvitation",
    "WorkspaceStepUpProof",
    "accept_workspace_invitation",
    "change_workspace_membership_role",
    "create_workspace_invitation",
    "revoke_workspace_invitation",
    "revoke_workspace_membership",
    "set_business_read_policy",
    "transfer_workspace_ownership",
]
