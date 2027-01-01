"""Transaction authority helper includes every Knowledge owner coordinate."""

from __future__ import annotations

from app.db.principal_context import DatabasePrincipalContext, apply_database_principal


class _Dialect:
    name = "postgresql"


class _Bind:
    dialect = _Dialect()


class _Session:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def get_bind(self):
        return _Bind()

    def execute(self, _statement, parameters):
        self.values[parameters["name"]] = parameters["value"]


def test_knowledge_owner_coordinates_are_transaction_local_settings() -> None:
    session = _Session()
    apply_database_principal(
        session,
        DatabasePrincipalContext(
            tenant_id="tenant-a",
            owner_type="agent",
            organization_id="org-a",
            user_id="user-a",
            project_id="project-a",
            agent_id="agent-a",
            workspace_id="workspace-a",
        ),
    )
    assert session.values == {
        "youtab.tenant_id": "tenant-a",
        "youtab.owner_type": "agent",
        "youtab.organization_id": "org-a",
        "youtab.user_id": "user-a",
        "youtab.project_id": "project-a",
        "youtab.agent_id": "agent-a",
        "youtab.workspace_id": "workspace-a",
    }
