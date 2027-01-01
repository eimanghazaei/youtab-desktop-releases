"""Real PostgreSQL proof for the legacy private-authority backfill."""

from __future__ import annotations

import importlib.util
import json
import os
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.orm import Session

_REQUIRED = os.environ.get("YOUTAB_REQUIRE_WORKSPACE_AUTHORITY_MIGRATION_PG") == "1"
pytestmark = pytest.mark.skipif(
    not _REQUIRED,
    reason="0092 migration proof moves a dedicated real PostgreSQL database",
)

_GATEWAY = Path(__file__).resolve().parents[2]
_REVISION_0091 = "0091_memory_delete_authority"
_REVISION_0092 = "0092_private_ws_backfill"
_ID_NAMESPACE = uuid.UUID("c101a1f6-612d-4d82-a48c-f8cb109bef13")


def _database_url() -> str:
    url = os.environ.get("WORKSPACE_AUTHORITY_MIGRATION_TEST_DATABASE_URL", "")
    if not url:
        pytest.fail("WORKSPACE_AUTHORITY_MIGRATION_TEST_DATABASE_URL is required")
    if not url.startswith(("postgresql://", "postgresql+psycopg://")):
        pytest.fail("0092 migration proof requires a real PostgreSQL URL")
    return url


def _config(url: str) -> Config:
    config = Config(str(_GATEWAY / "alembic.ini"))
    config.set_main_option("script_location", str(_GATEWAY / "alembic"))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


def _current_revision(engine: sa.Engine) -> str | None:
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


def _bootstrap_0091_schema(engine: sa.Engine, config: Config) -> None:
    """Mirror the repository's production-compatible create-all bootstrap."""

    from app.db.database import Base
    from app.db.model_registry import register_all_models

    assert register_all_models()
    Base.metadata.create_all(engine)

    migration_path = _GATEWAY / "alembic" / "versions" / "0068_workspace_authority.py"
    spec = importlib.util.spec_from_file_location("_migration_0068_for_0092_test", migration_path)
    assert spec is not None and spec.loader is not None
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    with engine.begin() as connection:
        migration._install_postgresql_guards(Operations(MigrationContext.configure(connection)))

    # 0092 is data-only, so current metadata is exactly the 0091 schema. The
    # test executes every real 0092 upgrade/downgrade body after this stamp.
    command.stamp(config, _REVISION_0091)


def _stable_id(kind: str, user_id: str) -> str:
    return f"{kind}_{uuid.uuid5(_ID_NAMESPACE, f'{kind}:{user_id}').hex}"


def _insert_user(connection: sa.Connection, *, user_id: str, tenant_id: str, active: bool) -> None:
    connection.execute(
        sa.text(
            "INSERT INTO users (id, org_id, username, hashed_password, role, permissions, active, "
            "must_change_password, email_verified, locked, failed_login_count, mfa_enabled, "
            "webauthn_policy) VALUES ("
            ":user_id, :tenant_id, :username, 'unused', 'viewer', CAST('[]' AS json), :active, "
            "false, true, false, 0, false, 'webauthn_optional')"
        ),
        {
            "user_id": user_id,
            "tenant_id": tenant_id,
            "username": f"{user_id}@example.test",
            "active": active,
        },
    )


def _authority_rows(connection: sa.Connection) -> dict[str, list[tuple]]:
    statements = {
        "workspaces": (
            "SELECT id, tenant_id, kind, state, display_name, private_owner_user_id, "
            "organization_id, version, authority_epoch, created_by_user_id, created_at, updated_at "
            "FROM workspaces ORDER BY id"
        ),
        "memberships": (
            "SELECT id, tenant_id, workspace_id, user_id, generation, role, state, "
            "authorization_version, granted_by_user_id, accepted_invitation_id, activated_at, "
            "revoked_at, revoked_by_user_id, revoked_reason, created_at, updated_at "
            "FROM workspace_memberships ORDER BY id"
        ),
        "events": (
            "SELECT id, event_kind, occurred_at, tenant_id, workspace_id, actor_user_id, "
            "subject_user_id, membership_id, invitation_id, authorization_version, "
            "workspace_epoch, correlation_ref FROM workspace_authority_events ORDER BY id"
        ),
        "outbox": (
            "SELECT id, event_id, topic, tenant_id, workspace_id, created_at, attempt_count, "
            "published_at FROM workspace_outbox ORDER BY id"
        ),
        "audit": (
            "SELECT id, org_id, user_id, kind, payload, actor_user_id, occurred_at "
            "FROM auth_audit_log WHERE kind = 'private_workspace_provisioned' ORDER BY id"
        ),
    }
    return {
        name: [tuple(row) for row in connection.execute(sa.text(statement)).all()]
        for name, statement in statements.items()
    }


def _user_authority(connection: sa.Connection, user_id: str) -> dict[str, tuple]:
    workspace = connection.execute(
        sa.text(
            "SELECT id, tenant_id, kind, state, private_owner_user_id, version, authority_epoch, "
            "created_by_user_id FROM workspaces WHERE private_owner_user_id = :user_id"
        ),
        {"user_id": user_id},
    ).one()
    membership = connection.execute(
        sa.text(
            "SELECT id, tenant_id, workspace_id, user_id, generation, role, state, "
            "authorization_version, granted_by_user_id FROM workspace_memberships "
            "WHERE workspace_id = :workspace_id"
        ),
        {"workspace_id": workspace.id},
    ).one()
    event = connection.execute(
        sa.text(
            "SELECT id, event_kind, tenant_id, workspace_id, actor_user_id, subject_user_id, "
            "membership_id, authorization_version, workspace_epoch, correlation_ref "
            "FROM workspace_authority_events WHERE workspace_id = :workspace_id"
        ),
        {"workspace_id": workspace.id},
    ).one()
    outbox = connection.execute(
        sa.text(
            "SELECT id, event_id, topic, tenant_id, workspace_id, attempt_count, published_at "
            "FROM workspace_outbox WHERE event_id = :event_id"
        ),
        {"event_id": event.id},
    ).one()
    audit = connection.execute(
        sa.text(
            "SELECT org_id, user_id, actor_user_id, kind, payload FROM auth_audit_log "
            "WHERE user_id = :user_id AND kind = 'private_workspace_provisioned'"
        ),
        {"user_id": user_id},
    ).one()
    return {
        "workspace": tuple(workspace),
        "membership": tuple(membership),
        "event": tuple(event),
        "outbox": tuple(outbox),
        "audit": tuple(audit),
    }


def test_0092_backfills_exact_authority_refuses_partial_and_is_reversible() -> None:
    from app.db.user_models import User
    from app.office.authorization import WorkspacePolicySnapshot, resolve_workspace_scope
    from app.office.capabilities import WorkspaceCapability
    from app.office.provisioning_service import provision_private_workspace

    url = _database_url()
    engine = sa.create_engine(url)
    config = _config(url)
    suffix = uuid.uuid4().hex
    active_id = f"0092-active-{suffix}"
    sibling_id = f"0092-sibling-{suffix}"
    inactive_id = f"0092-inactive-{suffix}"
    complete_id = f"0092-complete-{suffix}"
    partial_id = f"0092-partial-{suffix}"
    users = (active_id, sibling_id, inactive_id, complete_id, partial_id)

    assert _current_revision(engine) is None, "0092 proof requires an empty dedicated database"
    _bootstrap_0091_schema(engine, config)
    assert _current_revision(engine) == _REVISION_0091

    with engine.begin() as connection:
        _insert_user(connection, user_id=active_id, tenant_id=f"tenant-{active_id}", active=True)
        _insert_user(connection, user_id=sibling_id, tenant_id=f"tenant-{active_id}", active=True)
        _insert_user(
            connection, user_id=inactive_id, tenant_id=f"tenant-{inactive_id}", active=False
        )
        _insert_user(
            connection, user_id=complete_id, tenant_id=f"tenant-{complete_id}", active=True
        )
        _insert_user(connection, user_id=partial_id, tenant_id=f"tenant-{partial_id}", active=True)

    # Produce one exact existing runtime set; 0092 must retain it unchanged.
    with Session(engine) as session:
        complete_user = session.get(User, complete_id)
        assert complete_user is not None
        provision_private_workspace(session, user=complete_user, source="0092-existing-complete")
        session.commit()
    with engine.connect() as connection:
        complete_before = _user_authority(connection, complete_id)

    partial_workspace_id = _stable_id("private-workspace", partial_id)
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "INSERT INTO workspaces (id, tenant_id, kind, state, display_name, "
                "private_owner_user_id, organization_id, version, authority_epoch, "
                "created_by_user_id) VALUES (:workspace_id, :tenant_id, 'private', 'active', "
                "'Private workspace', :user_id, NULL, 1, 1, :user_id)"
            ),
            {
                "workspace_id": partial_workspace_id,
                "tenant_id": f"tenant-{partial_id}",
                "user_id": partial_id,
            },
        )

    with pytest.raises(RuntimeError, match="partial or contradictory.*" + partial_id):
        command.upgrade(config, _REVISION_0092)
    assert _current_revision(engine) == _REVISION_0091
    with engine.connect() as connection:
        # The complete preflight occurs before any backfill insert.
        assert connection.execute(sa.text("SELECT count(*) FROM workspaces")).scalar_one() == 2
        assert _user_authority(connection, complete_id) == complete_before

    with engine.begin() as connection:
        connection.execute(
            sa.text("DELETE FROM workspaces WHERE id = :workspace_id"),
            {"workspace_id": partial_workspace_id},
        )

    command.upgrade(config, _REVISION_0092)
    assert _current_revision(engine) == _REVISION_0092
    with engine.connect() as connection:
        assert _user_authority(connection, complete_id) == complete_before
        assert connection.execute(sa.text("SELECT count(*) FROM workspaces")).scalar_one() == 5
        assert (
            connection.execute(sa.text("SELECT count(*) FROM workspace_memberships")).scalar_one()
            == 5
        )
        assert (
            connection.execute(
                sa.text("SELECT count(*) FROM workspace_authority_events")
            ).scalar_one()
            == 5
        )
        assert (
            connection.execute(sa.text("SELECT count(*) FROM workspace_outbox")).scalar_one() == 5
        )
        assert (
            connection.execute(
                sa.text(
                    "SELECT count(*) FROM auth_audit_log "
                    "WHERE kind = 'private_workspace_provisioned'"
                )
            ).scalar_one()
            == 5
        )
        for user_id in users:
            authority = _user_authority(connection, user_id)
            assert authority["workspace"][0] == _stable_id("private-workspace", user_id)
            assert authority["membership"][0] == _stable_id("private-membership", user_id)
            assert authority["event"][0] == _stable_id("private-workspace-event", user_id)
            assert authority["outbox"][0] == _stable_id("private-workspace-outbox", user_id)
        generated = _user_authority(connection, active_id)
        assert generated["event"][4] is None
        assert generated["event"][9].startswith("correlation:provision:")
        assert generated["outbox"][5:] == (0, None)
        assert generated["audit"][2] is None
        assert json.loads(generated["audit"][4]) == {
            "source": "migration_0092_legacy_backfill",
            "workspace_id": _stable_id("private-workspace", active_id),
            "membership_id": _stable_id("private-membership", active_id),
        }
        inactive_authority = _user_authority(connection, inactive_id)
        assert inactive_authority["workspace"][3] == "active"
        assert inactive_authority["membership"][6] == "active"
        retained = _authority_rows(connection)

    policy = WorkspacePolicySnapshot(
        tenant_policy=frozenset(WorkspaceCapability),
        workspace_policy=frozenset(WorkspaceCapability),
        entitlement=frozenset(WorkspaceCapability),
    )
    with Session(engine) as session:
        for user_id in (active_id, sibling_id, complete_id, partial_id):
            scope = resolve_workspace_scope(
                session,
                principal_user_id=user_id,
                policy=policy,
                required_capability=WorkspaceCapability.WRITE_CONTENT,
            )
            assert scope.workspace_id == _stable_id("private-workspace", user_id)
            assert scope.membership_id == _stable_id("private-membership", user_id)
            assert scope.membership_generation == 1
            assert scope.authorization_version == 1
            assert scope.workspace_epoch == 1

    # Inactive principals receive durable authority but cannot resolve it. If
    # normal account recovery later reactivates the user, the same canonical
    # authority is ready without a second repair path.
    with engine.begin() as connection:
        connection.execute(
            sa.text("UPDATE users SET active = true WHERE id = :user_id"),
            {"user_id": inactive_id},
        )
    with Session(engine) as session:
        reactivated = resolve_workspace_scope(
            session,
            principal_user_id=inactive_id,
            policy=policy,
            required_capability=WorkspaceCapability.WRITE_CONTENT,
        )
        assert reactivated.workspace_id == _stable_id("private-workspace", inactive_id)
        assert reactivated.membership_id == _stable_id("private-membership", inactive_id)

    command.downgrade(config, _REVISION_0091)
    assert _current_revision(engine) == _REVISION_0091
    with engine.connect() as connection:
        assert _authority_rows(connection) == retained

    command.upgrade(config, _REVISION_0092)
    assert _current_revision(engine) == _REVISION_0092
    with engine.connect() as connection:
        assert _authority_rows(connection) == retained

        migration_path = (
            _GATEWAY / "alembic" / "versions" / "0092_private_workspace_authority_backfill.py"
        )
        spec = importlib.util.spec_from_file_location(
            "_migration_0092_deadline_test", migration_path
        )
        assert spec is not None and spec.loader is not None
        migration = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(migration)
        expired = migration._MigrationDeadline(
            connection,
            expires_at=migration.time.monotonic() - 1,
        )
        with pytest.raises(
            migration.PrivateWorkspaceBackfillError,
            match="transaction-wide migration deadline exceeded",
        ):
            expired.execute(sa.text("SELECT 1"))

        class _FakePostgresBind:
            dialect = type("Dialect", (), {"name": "postgresql"})()

            def __init__(self) -> None:
                self.statements: list[str] = []

            def execute(self, statement, _parameters=None):
                self.statements.append(str(statement))

        fake_bind = _FakePostgresBind()
        monotonic_values = iter((0.0, 0.0, 0.0, 31.0))
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(migration.op, "get_bind", lambda: fake_bind)
            monkeypatch.setattr(migration.time, "monotonic", lambda: next(monotonic_values))
            with pytest.raises(
                migration.PrivateWorkspaceBackfillError,
                match="transaction-wide migration deadline exceeded",
            ):
                migration.upgrade()
        assert any("LOCK TABLE users" in statement for statement in fake_bind.statements)
        assert not any("LOCK TABLE workspaces" in statement for statement in fake_bind.statements)
    engine.dispose()
