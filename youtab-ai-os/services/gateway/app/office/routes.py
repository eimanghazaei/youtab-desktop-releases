"""Versioned organization reads and exact-target employee onboarding."""

from __future__ import annotations

import uuid
from datetime import UTC

from app.auth.dependencies import get_current_user, require_active_account_session
from app.auth.mfa_service import active_phishing_resistant_step_up
from app.auth.step_up_models import SCOPE_BUSINESS_READ_POLICY
from app.db.database import SessionLocal
from fastapi import APIRouter, Depends, HTTPException, Path, Response
from pydantic import BaseModel, ConfigDict, Field

from .authorization import _resolve_business_scope, resolve_business_policy_scope, resolve_business_read_scope
from .enums import MembershipRole, WorkspaceCapability
from .errors import WorkspaceAccessDeniedError
from .membership_service import (
    WorkspaceStepUpProof, accept_workspace_invitation, create_workspace_invitation, set_business_read_policy,
)

router = APIRouter(prefix="/v1/office", tags=["office"])


class InviteEmployee(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    target_user_id: str = Field(min_length=1, max_length=128)
    target_email: str = Field(min_length=3, max_length=254)
    expected_policy_version: int = Field(ge=1)


@router.post("/workspaces/{workspace_id}/business-read/invite")
def invite_employee(
    body: InviteEmployee, response: Response,
    workspace_id: str = Path(min_length=1, max_length=128),
    user: dict = Depends(get_current_user),
) -> dict[str, str]:
    """Only policy owners may issue a member invite. Never grant a new tenant entitlement."""
    with SessionLocal() as db:
        require_active_account_session(db, user=user)
        try:
            scope = _resolve_business_scope(
                db, principal_user_id=user["user_id"], workspace_locator=workspace_id,
                capability=WorkspaceCapability.MANAGE_INVITATIONS, require_enabled=True,
            )
            owner = resolve_business_policy_scope(db, principal_user_id=user["user_id"], workspace_locator=workspace_id)
            grant = active_phishing_resistant_step_up(
                db, user_id=user["user_id"], org_id=user["tenant_id"], scope=SCOPE_BUSINESS_READ_POLICY,
            )
            if not grant or scope.tenant_id != user["tenant_id"] or owner.membership_id != scope.membership_id:
                raise WorkspaceAccessDeniedError("invitation_unavailable")
            expiry = grant.expires_at
            created = create_workspace_invitation(
                db, actor_scope=scope, target_user_id=body.target_user_id, target_email=body.target_email,
                offered_role=MembershipRole.MEMBER, policy_version=body.expected_policy_version,
                step_up=WorkspaceStepUpProof(
                    user_id=scope.user_id, tenant_id=scope.tenant_id, workspace_id=scope.workspace_id,
                    membership_id=scope.membership_id, authorization_version=scope.authorization_version,
                    valid_until=expiry if expiry.tzinfo else expiry.replace(tzinfo=UTC), phishing_resistant=True,
                ), correlation_ref=f"correlation:{uuid.uuid4().hex}",
            )
            db.commit()
        except WorkspaceAccessDeniedError:
            raise HTTPException(403, "invitation_unavailable") from None
    response.headers["Cache-Control"] = "no-store"
    return {"secret": created.secret, "workspace_id": workspace_id, "role": "member"}


class AcceptReadInvitation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    secret: str = Field(min_length=43, max_length=43, pattern=r"^[A-Za-z0-9_-]+$")


@router.post("/workspaces/{workspace_id}/business-read/accept")
def accept_read_invitation(
    body: AcceptReadInvitation,
    workspace_id: str = Path(min_length=1, max_length=128),
    user: dict = Depends(get_current_user),
) -> dict[str, str]:
    """Activate an exact-target invitation only if the existing read policy permits it."""
    with SessionLocal() as db:
        require_active_account_session(db, user=user)
        try:
            membership = accept_workspace_invitation(
                db, authenticated_user_id=user["user_id"], invitation_secret=body.secret,
                correlation_ref=f"correlation:{uuid.uuid4().hex}",
            )
            if membership.workspace_id != workspace_id or membership.role != "member":
                raise WorkspaceAccessDeniedError("invitation_unavailable")
            db.flush()
            scope = resolve_business_read_scope(
                db, principal_user_id=user["user_id"], workspace_locator=workspace_id,
            )
            if scope.tenant_id != user["tenant_id"] or scope.membership_id != membership.id:
                raise WorkspaceAccessDeniedError("invitation_unavailable")
            db.commit()
        except WorkspaceAccessDeniedError:
            raise HTTPException(403, "invitation_unavailable") from None
    return {"workspace_id": workspace_id, "role": "member"}


class BusinessReadPolicyChange(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    enabled: bool
    expected_policy_version: int = Field(ge=1)


@router.patch("/workspaces/{workspace_id}/business-read")
def change_business_read_policy(
    body: BusinessReadPolicyChange,
    workspace_id: str = Path(min_length=1, max_length=128),
    user: dict = Depends(get_current_user),
) -> dict[str, object]:
    """A valid generic OTP grant cannot activate this workspace capability."""
    with SessionLocal() as db:
        try:
            require_active_account_session(db, user=user)
            scope = resolve_business_policy_scope(
                db, principal_user_id=user["user_id"], workspace_locator=workspace_id,
            )
            grant = active_phishing_resistant_step_up(
                db, user_id=user["user_id"], org_id=user["tenant_id"],
                scope=SCOPE_BUSINESS_READ_POLICY,
            )
            if grant is None:
                raise WorkspaceAccessDeniedError("step_up_required")
            valid_until = grant.expires_at
            if valid_until.tzinfo is None:
                valid_until = valid_until.replace(tzinfo=UTC)
            set_business_read_policy(
                db, actor_scope=scope, enabled=body.enabled,
                expected_policy_version=body.expected_policy_version,
                step_up=WorkspaceStepUpProof(
                    user_id=scope.user_id, tenant_id=scope.tenant_id,
                    workspace_id=scope.workspace_id, membership_id=scope.membership_id,
                    authorization_version=scope.authorization_version,
                    valid_until=valid_until, phishing_resistant=True,
                ),
                correlation_ref=f"correlation:{uuid.uuid4().hex}",
            )
            db.commit()
        except WorkspaceAccessDeniedError:
            raise HTTPException(status_code=403, detail="business_read_policy_denied") from None
    return {"enabled": body.enabled, "policy_version": body.expected_policy_version}
