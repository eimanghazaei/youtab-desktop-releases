"""Fixed role bundles for Workspace Authority version 1."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from .enums import MembershipRole, WorkspaceCapability

ROLE_BUNDLE_VERSION: Final[int] = 1

_ROLE_CAPABILITIES = {
    MembershipRole.OWNER: frozenset(WorkspaceCapability),
    MembershipRole.ADMIN: frozenset(
        {
            WorkspaceCapability.VIEW_METADATA,
            WorkspaceCapability.READ_CONTENT,
            WorkspaceCapability.WRITE_CONTENT,
            WorkspaceCapability.MANAGE_MEMBERS,
            WorkspaceCapability.MANAGE_INVITATIONS,
            WorkspaceCapability.VIEW_AUDIT,
        }
    ),
    MembershipRole.MEMBER: frozenset(
        {
            WorkspaceCapability.VIEW_METADATA,
            WorkspaceCapability.READ_CONTENT,
            WorkspaceCapability.WRITE_CONTENT,
        }
    ),
    MembershipRole.AUDITOR: frozenset(
        {WorkspaceCapability.VIEW_METADATA, WorkspaceCapability.VIEW_AUDIT}
    ),
}

ROLE_CAPABILITIES: Final[Mapping[MembershipRole, frozenset[WorkspaceCapability]]] = (
    MappingProxyType(_ROLE_CAPABILITIES)
)


def capabilities_for_role(role: MembershipRole) -> frozenset[WorkspaceCapability]:
    """Return the immutable server-defined bundle; unknown roles fail closed."""

    return ROLE_CAPABILITIES.get(role, frozenset())


def effective_capabilities(
    *,
    role: MembershipRole,
    tenant_policy: frozenset[WorkspaceCapability],
    workspace_policy: frozenset[WorkspaceCapability],
    entitlement: frozenset[WorkspaceCapability],
    explicit_denies: frozenset[WorkspaceCapability] = frozenset(),
) -> frozenset[WorkspaceCapability]:
    """Intersect every authority source and apply denial last."""

    return (
        capabilities_for_role(role) & tenant_policy & workspace_policy & entitlement
    ) - explicit_denies
