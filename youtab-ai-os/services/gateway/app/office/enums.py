"""Closed, versioned vocabulary for Workspace Authority contracts."""

from enum import Enum


class WorkspaceKind(str, Enum):
    PRIVATE = "private"
    ORGANIZATION = "organization"


class WorkspaceState(str, Enum):
    ACTIVE = "active"
    SUSPENDED = "suspended"
    ARCHIVED = "archived"


class MembershipRole(str, Enum):
    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"
    AUDITOR = "auditor"


class MembershipState(str, Enum):
    ACTIVE = "active"
    REVOKED = "revoked"


class InvitationState(str, Enum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REVOKED = "revoked"
    EXPIRED = "expired"


class OrganizationAuthorityState(str, Enum):
    PENDING = "pending"
    VERIFIED_ACTIVE = "verified_active"
    SUSPENDED = "suspended"
    REVOKED = "revoked"


class ReconciliationState(str, Enum):
    PENDING = "pending"
    SATISFIED = "satisfied"
    FAILED = "failed"


class WorkspaceCapability(str, Enum):
    """Atomic capabilities; callers must additionally apply policy and explicit denies."""

    VIEW_METADATA = "workspace.view_metadata"
    READ_CONTENT = "workspace.read_content"
    WRITE_CONTENT = "workspace.write_content"
    MANAGE_MEMBERS = "workspace.manage_members"
    MANAGE_INVITATIONS = "workspace.manage_invitations"
    MANAGE_POLICY = "workspace.manage_policy"
    TRANSFER_OWNERSHIP = "workspace.transfer_ownership"
    VIEW_AUDIT = "workspace.view_audit"


class AuthorityEventKind(str, Enum):
    WORKSPACE_CREATED = "workspace.created"
    INVITATION_CREATED = "invitation.created"
    INVITATION_ACCEPTED = "invitation.accepted"
    INVITATION_REVOKED = "invitation.revoked"
    INVITATION_EXPIRED = "invitation.expired"
    MEMBERSHIP_ACTIVATED = "membership.activated"
    MEMBERSHIP_ROLE_CHANGED = "membership.role_changed"
    MEMBERSHIP_REVOKED = "membership.revoked"
    OWNERSHIP_TRANSFERRED = "ownership.transferred"
    ACCESS_DENIED = "access.denied"
    POLICY_CHANGED = "policy.changed"
