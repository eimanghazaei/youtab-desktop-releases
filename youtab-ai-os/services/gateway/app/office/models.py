"""Persistent Workspace Authority records governed by ADR-0039.

These models contain authority state only. They deliberately expose no request schemas and perform
no provisioning, authorization resolution, routing, or transaction management.
"""

from __future__ import annotations

from app.db.database import Base
from app.db.org_models import Organization as Organization  # register the FK target with Base
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
    text,
)


class OrganizationWorkspaceAuthorityRecord(Base):
    __tablename__ = "organization_workspace_authorities"

    id = Column(String(128), primary_key=True)
    tenant_id = Column(String(128), nullable=False)
    organization_id = Column(String(128), ForeignKey("organizations.id"), nullable=False)
    state = Column(String(32), nullable=False)
    verification_provenance_ref = Column(String(128), nullable=True)
    policy_version = Column(Integer, nullable=False)
    entitlement_version = Column(Integer, nullable=False)
    security_posture_satisfied = Column(Boolean, nullable=False, default=False)
    verification_valid_until = Column(DateTime(timezone=True), nullable=True)
    authority_epoch = Column(Integer, nullable=False)
    reconciliation_state = Column(String(32), nullable=False)
    verified_by_user_id = Column(String(128), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        ForeignKeyConstraint(["verified_by_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        UniqueConstraint("tenant_id", "organization_id", name="uq_org_workspace_authority_scope"),
        CheckConstraint("tenant_id = organization_id", name="ck_org_workspace_authority_tenant"),
        CheckConstraint(
            "state IN ('pending','verified_active','suspended','revoked')",
            name="ck_org_workspace_authority_state",
        ),
        CheckConstraint(
            "reconciliation_state IN ('pending','satisfied','failed')",
            name="ck_org_workspace_authority_reconciliation",
        ),
        CheckConstraint("policy_version >= 1", name="ck_org_workspace_authority_policy_version"),
        CheckConstraint(
            "entitlement_version >= 1", name="ck_org_workspace_authority_entitlement_version"
        ),
        CheckConstraint("authority_epoch >= 1", name="ck_org_workspace_authority_epoch"),
        CheckConstraint(
            "state <> 'verified_active' OR "
            "(verification_provenance_ref IS NOT NULL AND verification_valid_until IS NOT NULL "
            "AND verified_by_user_id IS NOT NULL AND security_posture_satisfied = true "
            "AND reconciliation_state = 'satisfied')",
            name="ck_org_workspace_authority_verified_evidence",
        ),
        Index("ix_org_workspace_authority_state", "tenant_id", "state"),
    )


class WorkspaceRecord(Base):
    __tablename__ = "workspaces"

    id = Column(String(128), primary_key=True)
    tenant_id = Column(String(128), nullable=False)
    kind = Column(String(32), nullable=False)
    state = Column(String(32), nullable=False)
    display_name = Column(String(160), nullable=False)
    private_owner_user_id = Column(String(128), nullable=True)
    organization_id = Column(String(128), nullable=True)
    version = Column(Integer, nullable=False)
    authority_epoch = Column(Integer, nullable=False)
    business_read_enabled = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    business_read_policy_version = Column(Integer, nullable=True)
    created_by_user_id = Column(String(128), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("id", "tenant_id", name="uq_workspaces_id_tenant"),
        UniqueConstraint("private_owner_user_id", name="uq_workspaces_private_owner"),
        ForeignKeyConstraint(["private_owner_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        ForeignKeyConstraint(["created_by_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        ForeignKeyConstraint(
            ["tenant_id", "organization_id"],
            [
                "organization_workspace_authorities.tenant_id",
                "organization_workspace_authorities.organization_id",
            ],
        ),
        CheckConstraint("kind IN ('private','organization')", name="ck_workspaces_kind"),
        CheckConstraint("state IN ('active','suspended','archived')", name="ck_workspaces_state"),
        CheckConstraint("version >= 1", name="ck_workspaces_version"),
        CheckConstraint("authority_epoch >= 1", name="ck_workspaces_authority_epoch"),
        CheckConstraint(
            "business_read_enabled = false OR business_read_policy_version >= 1",
            name="ck_workspaces_business_read_policy_version",
        ),
        CheckConstraint(
            "(kind = 'private' AND private_owner_user_id IS NOT NULL AND organization_id IS NULL) "
            "OR (kind = 'organization' AND private_owner_user_id IS NULL AND organization_id IS NOT NULL)",
            name="ck_workspaces_binding",
        ),
        Index("ix_workspaces_tenant_state", "tenant_id", "state"),
    )


class WorkspaceMembershipRecord(Base):
    __tablename__ = "workspace_memberships"

    id = Column(String(128), primary_key=True)
    tenant_id = Column(String(128), nullable=False)
    workspace_id = Column(String(128), nullable=False)
    user_id = Column(String(128), nullable=False)
    generation = Column(Integer, nullable=False)
    role = Column(String(32), nullable=False)
    state = Column(String(32), nullable=False)
    authorization_version = Column(Integer, nullable=False)
    granted_by_user_id = Column(String(128), nullable=False)
    accepted_invitation_id = Column(String(128), nullable=True)
    activated_at = Column(DateTime(timezone=True), nullable=False)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    revoked_by_user_id = Column(String(128), nullable=True)
    revoked_reason = Column(String(256), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "tenant_id"], ["workspaces.id", "workspaces.tenant_id"]
        ),
        ForeignKeyConstraint(["user_id", "tenant_id"], ["users.id", "users.org_id"]),
        ForeignKeyConstraint(["granted_by_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        ForeignKeyConstraint(["revoked_by_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        UniqueConstraint(
            "workspace_id", "user_id", "generation", name="uq_workspace_membership_generation"
        ),
        UniqueConstraint(
            "id", "tenant_id", "workspace_id", name="uq_workspace_memberships_id_scope"
        ),
        CheckConstraint("generation >= 1", name="ck_workspace_memberships_generation"),
        CheckConstraint(
            "authorization_version >= 1", name="ck_workspace_memberships_authorization_version"
        ),
        CheckConstraint(
            "role IN ('owner','admin','member','auditor')", name="ck_workspace_memberships_role"
        ),
        CheckConstraint("state IN ('active','revoked')", name="ck_workspace_memberships_state"),
        CheckConstraint(
            "(state = 'active' AND revoked_at IS NULL AND revoked_by_user_id IS NULL) OR "
            "(state = 'revoked' AND revoked_at IS NOT NULL AND revoked_by_user_id IS NOT NULL)",
            name="ck_workspace_memberships_revocation",
        ),
        Index("ix_workspace_memberships_scope", "tenant_id", "workspace_id", "user_id"),
        Index(
            "uq_workspace_memberships_active_user",
            "workspace_id",
            "user_id",
            unique=True,
            postgresql_where=text("state = 'active'"),
            sqlite_where=text("state = 'active'"),
        ),
    )


class WorkspaceInvitationRecord(Base):
    __tablename__ = "workspace_invitations"

    id = Column(String(128), primary_key=True)
    tenant_id = Column(String(128), nullable=False)
    workspace_id = Column(String(128), nullable=False)
    target_user_id = Column(String(128), nullable=False)
    target_identity_ref = Column(String(128), nullable=False)
    target_email_normalized = Column(String(320), nullable=False)
    offered_role = Column(String(32), nullable=False)
    inviter_user_id = Column(String(128), nullable=False)
    inviter_membership_id = Column(
        String(128), ForeignKey("workspace_memberships.id"), nullable=False
    )
    inviter_authorization_version = Column(Integer, nullable=False)
    policy_version = Column(Integer, nullable=False)
    verifier_algorithm = Column(String(16), nullable=False, default="sha256")
    verifier_algorithm_version = Column(Integer, nullable=False, default=1)
    verifier_digest = Column(String(64), nullable=False, unique=True)
    nonce_id = Column(String(128), nullable=False, unique=True)
    provenance_ref = Column(String(128), nullable=False)
    state = Column(String(32), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    expires_at = Column(DateTime(timezone=True), nullable=False)
    consumed_at = Column(DateTime(timezone=True), nullable=True)
    revoked_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "tenant_id"], ["workspaces.id", "workspaces.tenant_id"]
        ),
        ForeignKeyConstraint(["target_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        ForeignKeyConstraint(["inviter_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        UniqueConstraint(
            "id", "tenant_id", "workspace_id", name="uq_workspace_invitations_id_scope"
        ),
        CheckConstraint(
            "offered_role IN ('owner','admin','member','auditor')",
            name="ck_workspace_invitations_role",
        ),
        CheckConstraint(
            "state IN ('pending','accepted','revoked','expired')",
            name="ck_workspace_invitations_state",
        ),
        CheckConstraint(
            "inviter_authorization_version >= 1", name="ck_workspace_invitations_inviter_version"
        ),
        CheckConstraint("policy_version >= 1", name="ck_workspace_invitations_policy_version"),
        CheckConstraint(
            "verifier_algorithm = 'sha256' AND verifier_algorithm_version = 1 "
            "AND length(verifier_digest) = 64",
            name="ck_workspace_invitations_verifier",
        ),
        CheckConstraint("expires_at > created_at", name="ck_workspace_invitations_positive_expiry"),
        CheckConstraint(
            "(state = 'accepted' AND consumed_at IS NOT NULL AND consumed_at >= created_at "
            "AND consumed_at < expires_at) OR (state <> 'accepted' AND consumed_at IS NULL)",
            name="ck_workspace_invitations_consumption",
        ),
        Index("ix_workspace_invitations_scope", "tenant_id", "workspace_id", "state"),
    )


class WorkspaceAuthorityEventRecord(Base):
    __tablename__ = "workspace_authority_events"

    id = Column(String(128), primary_key=True)
    event_kind = Column(String(64), nullable=False)
    occurred_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    tenant_id = Column(String(128), nullable=False)
    workspace_id = Column(String(128), nullable=False)
    actor_user_id = Column(String(128), nullable=True)
    subject_user_id = Column(String(128), nullable=True)
    membership_id = Column(String(128), nullable=True)
    invitation_id = Column(String(128), nullable=True)
    authorization_version = Column(Integer, nullable=False)
    workspace_epoch = Column(Integer, nullable=False)
    correlation_ref = Column(String(128), nullable=False)

    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "tenant_id"], ["workspaces.id", "workspaces.tenant_id"]
        ),
        ForeignKeyConstraint(["actor_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        ForeignKeyConstraint(["subject_user_id", "tenant_id"], ["users.id", "users.org_id"]),
        ForeignKeyConstraint(
            ["membership_id", "tenant_id", "workspace_id"],
            [
                "workspace_memberships.id",
                "workspace_memberships.tenant_id",
                "workspace_memberships.workspace_id",
            ],
        ),
        ForeignKeyConstraint(
            ["invitation_id", "tenant_id", "workspace_id"],
            [
                "workspace_invitations.id",
                "workspace_invitations.tenant_id",
                "workspace_invitations.workspace_id",
            ],
        ),
        UniqueConstraint(
            "id", "tenant_id", "workspace_id", name="uq_workspace_authority_events_id_scope"
        ),
        CheckConstraint(
            "authorization_version >= 1", name="ck_workspace_authority_events_auth_version"
        ),
        CheckConstraint("workspace_epoch >= 1", name="ck_workspace_authority_events_epoch"),
        Index(
            "ix_workspace_authority_events_scope_time", "tenant_id", "workspace_id", "occurred_at"
        ),
    )


class WorkspaceOutboxRecord(Base):
    __tablename__ = "workspace_outbox"

    id = Column(String(128), primary_key=True)
    event_id = Column(String(128), nullable=False, unique=True)
    topic = Column(String(64), nullable=False, default="workspace.authority.v1")
    tenant_id = Column(String(128), nullable=False)
    workspace_id = Column(String(128), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    attempt_count = Column(Integer, nullable=False, default=0)
    published_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "tenant_id"], ["workspaces.id", "workspaces.tenant_id"]
        ),
        ForeignKeyConstraint(
            ["event_id", "tenant_id", "workspace_id"],
            [
                "workspace_authority_events.id",
                "workspace_authority_events.tenant_id",
                "workspace_authority_events.workspace_id",
            ],
        ),
        CheckConstraint("topic = 'workspace.authority.v1'", name="ck_workspace_outbox_topic"),
        CheckConstraint("attempt_count >= 0", name="ck_workspace_outbox_attempt_count"),
        Index("ix_workspace_outbox_unpublished", "published_at", "created_at"),
    )


__all__ = [
    "OrganizationWorkspaceAuthorityRecord",
    "WorkspaceAuthorityEventRecord",
    "WorkspaceInvitationRecord",
    "WorkspaceMembershipRecord",
    "WorkspaceOutboxRecord",
    "WorkspaceRecord",
]
