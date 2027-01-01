import pytest
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope
from pydantic import ValidationError


def _scope(**updates: object) -> WorkspaceScope:
    values = {
        "tenant_id": "tenant-1",
        "workspace_id": "workspace-1",
        "user_id": "user-1",
        "membership_id": "membership-1",
        "membership_generation": 1,
        "authorization_version": 1,
        "workspace_epoch": 1,
        "workspace_kind": WorkspaceKind.PRIVATE,
        "capabilities": frozenset(
            {WorkspaceCapability.VIEW_METADATA, WorkspaceCapability.READ_CONTENT}
        ),
    }
    values.update(updates)
    return WorkspaceScope(**values)


def test_scope_is_immutable_and_rejects_unknown_input() -> None:
    scope = _scope()
    with pytest.raises(ValidationError):
        scope.workspace_epoch = 2  # type: ignore[misc]
    with pytest.raises(ValidationError):
        _scope(client_claimed_role="owner")


@pytest.mark.parametrize(
    "capability",
    [
        WorkspaceCapability.MANAGE_MEMBERS,
        WorkspaceCapability.MANAGE_INVITATIONS,
        WorkspaceCapability.TRANSFER_OWNERSHIP,
    ],
)
def test_private_scope_rejects_team_capabilities(capability: WorkspaceCapability) -> None:
    with pytest.raises(ValidationError, match="private workspace cannot carry teamwork"):
        _scope(capabilities=frozenset({capability}))


def test_scope_rejects_coerced_versions_and_wildcard_identifiers() -> None:
    with pytest.raises(ValidationError):
        _scope(workspace_epoch="1")
    with pytest.raises(ValidationError):
        _scope(tenant_id="*")
