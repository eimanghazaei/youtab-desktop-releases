"""Pure Workspace Authority contracts.

Runtime authorization and mutation services are imported from their explicit
modules. Keeping the package root contract-only prevents a leaf type import
from registering the Office persistence graph in unrelated SQLAlchemy users.
"""

from .capabilities import ROLE_BUNDLE_VERSION, capabilities_for_role, effective_capabilities
from .contracts import (
    InvitationVerifierDigest,
    OrganizationWorkspaceAuthority,
    Workspace,
    WorkspaceAuthorityEvent,
    WorkspaceInvitation,
    WorkspaceMembership,
    WorkspaceOutboxRecord,
)
from .eligibility import (
    OrganizationEligibilityFacts,
    organization_workspace_is_eligible,
    require_organization_workspace_eligibility,
)
from .scope import WorkspaceScope

__all__ = [
    "ROLE_BUNDLE_VERSION",
    "InvitationVerifierDigest",
    "OrganizationEligibilityFacts",
    "OrganizationWorkspaceAuthority",
    "Workspace",
    "WorkspaceAuthorityEvent",
    "WorkspaceInvitation",
    "WorkspaceMembership",
    "WorkspaceOutboxRecord",
    "WorkspaceScope",
    "capabilities_for_role",
    "effective_capabilities",
    "organization_workspace_is_eligible",
    "require_organization_workspace_eligibility",
]
