"""ORM metadata matches the frozen Workspace Authority persistence boundary."""

from app.db.database import Base
from app.db.model_registry import register_all_models
from app.ops.db_acl_policy import GOVERNED_TABLE_PRIVILEGES

TABLES = {
    "organization_workspace_authorities",
    "workspaces",
    "workspace_memberships",
    "workspace_invitations",
    "workspace_authority_events",
    "workspace_outbox",
}


def test_canonical_registry_exposes_every_authority_table() -> None:
    modules = register_all_models()
    assert "app.office.models" in modules
    assert set(Base.metadata.tables) >= TABLES


def test_authority_tables_never_grant_runtime_delete() -> None:
    for table in TABLES:
        assert table in GOVERNED_TABLE_PRIVILEGES
        assert "DELETE" not in GOVERNED_TABLE_PRIVILEGES[table]


def test_event_is_append_only_and_outbox_is_delivery_mutable() -> None:
    assert GOVERNED_TABLE_PRIVILEGES["workspace_authority_events"] == frozenset(
        {"SELECT", "INSERT"}
    )
    assert GOVERNED_TABLE_PRIVILEGES["workspace_outbox"] == frozenset(
        {"SELECT", "INSERT", "UPDATE"}
    )


def test_user_has_composite_tenant_identity_key() -> None:
    constraints = {constraint.name for constraint in Base.metadata.tables["users"].constraints}
    assert "uq_users_id_org_id" in constraints
