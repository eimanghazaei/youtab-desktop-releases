from app.office.capabilities import (
    ROLE_BUNDLE_VERSION,
    capabilities_for_role,
    effective_capabilities,
)
from app.office.enums import MembershipRole, WorkspaceCapability


def test_role_bundles_are_versioned_and_immutable() -> None:
    assert ROLE_BUNDLE_VERSION == 1
    assert WorkspaceCapability.TRANSFER_OWNERSHIP in capabilities_for_role(MembershipRole.OWNER)
    assert WorkspaceCapability.TRANSFER_OWNERSHIP not in capabilities_for_role(MembershipRole.ADMIN)
    assert WorkspaceCapability.READ_CONTENT not in capabilities_for_role(MembershipRole.AUDITOR)


def test_effective_capability_is_intersection_with_deny_winning() -> None:
    allowed = frozenset(WorkspaceCapability)
    result = effective_capabilities(
        role=MembershipRole.MEMBER,
        tenant_policy=allowed,
        workspace_policy=allowed,
        entitlement=allowed,
        explicit_denies=frozenset({WorkspaceCapability.WRITE_CONTENT}),
    )
    assert result == {
        WorkspaceCapability.VIEW_METADATA,
        WorkspaceCapability.READ_CONTENT,
    }
