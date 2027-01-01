from app.office.enums import MembershipRole, WorkspaceKind


def test_workspace_kind_is_closed() -> None:
    assert {kind.value for kind in WorkspaceKind} == {"private", "organization"}


def test_roles_are_fixed() -> None:
    assert {role.value for role in MembershipRole} == {"owner", "admin", "member", "auditor"}
