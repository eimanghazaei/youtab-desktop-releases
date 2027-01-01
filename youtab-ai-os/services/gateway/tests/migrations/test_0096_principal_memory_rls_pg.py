"""Real PostgreSQL proof for principal-aware governed Memory RLS."""

from __future__ import annotations

import importlib.util
import os
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.db.principal_context import DatabasePrincipalContext, apply_database_principal
from sqlalchemy.orm import Session

pytestmark = pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL", "").startswith("postgresql"),
    reason="TEST_DATABASE_URL must name disposable PostgreSQL",
)

_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "0096_principal_aware_memory_rls.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "_migration_0096_principal_memory_rls", _MIGRATION_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
MIGRATION = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MIGRATION)
TABLES = (
    "memory_episodic",
    "memory_reflective",
    "memory_short_term",
    "memory_semantic",
    "memory_procedural",
)


def test_revision_follows_final_canonical_wp12_chain():
    assert MIGRATION.revision == "0096_principal_memory_rls"
    assert MIGRATION.down_revision == "0095_governed_derived_memory"


@pytest.fixture()
def connection():
    engine = sa.create_engine(os.environ["TEST_DATABASE_URL"])
    role_suffix = uuid.uuid4().hex[:10]
    runtime = f"rls_runtime_{role_suffix}"
    migrator = f"rls_migrator_{role_suffix}"
    maintenance = "youtab_memory_maintenance"
    with engine.begin() as conn:
        conn.exec_driver_sql(f'CREATE ROLE "{runtime}" NOLOGIN NOSUPERUSER NOBYPASSRLS')
        conn.exec_driver_sql(
            f'CREATE ROLE "{migrator}" LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE '
            "NOREPLICATION NOBYPASSRLS"
        )
        exists = conn.scalar(
            sa.text("SELECT 1 FROM pg_roles WHERE rolname=:name"), {"name": maintenance}
        )
        if not exists:
            conn.exec_driver_sql(f'CREATE ROLE "{maintenance}" NOLOGIN NOSUPERUSER NOBYPASSRLS')
        conn.exec_driver_sql(
            "CREATE TABLE memory_authority_decisions (id text PRIMARY KEY, "
            "tenant_id text NOT NULL, user_id text, agent_id text, workspace_id text, "
            "membership_id text, membership_generation integer, "
            "workspace_authorization_version integer, workspace_epoch integer, "
            "actor_id text NOT NULL, decision text NOT NULL)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE workspaces (id text PRIMARY KEY, tenant_id text NOT NULL, state text NOT NULL, authority_epoch integer NOT NULL)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE workspace_memberships (id text PRIMARY KEY, tenant_id text NOT NULL, workspace_id text NOT NULL, user_id text NOT NULL, generation integer NOT NULL, authorization_version integer NOT NULL, state text NOT NULL)"
        )
        for table in TABLES:
            workspace_column = (
                ", workspace_id text" if table in {"memory_semantic", "memory_procedural"} else ""
            )
            conn.exec_driver_sql(
                f"CREATE TABLE {table} (id text PRIMARY KEY, tenant_id text NOT NULL, "
                f"user_id text, agent_id text, authority_decision_id text NOT NULL"
                f"{workspace_column})"
            )
        for table in (*TABLES, "memory_authority_decisions", "workspaces", "workspace_memberships"):
            conn.exec_driver_sql(f'ALTER TABLE {table} OWNER TO "{migrator}"')
        conn.exec_driver_sql(f'GRANT USAGE ON SCHEMA public TO "{runtime}", "{maintenance}"')
        conn.exec_driver_sql(
            f'GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO "{runtime}", "{maintenance}"'
        )
        context = MigrationContext.configure(conn)
        previous = MIGRATION.op
        MIGRATION.op = Operations(context)
        try:
            yield conn, runtime, migrator, maintenance
        finally:
            MIGRATION.op = previous
            conn.exec_driver_sql("RESET ROLE")
            for table in reversed(TABLES):
                conn.exec_driver_sql(f"DROP TABLE IF EXISTS {table} CASCADE")
            conn.exec_driver_sql("DROP TABLE IF EXISTS workspace_memberships CASCADE")
            conn.exec_driver_sql("DROP TABLE IF EXISTS workspaces CASCADE")
            conn.exec_driver_sql("DROP TABLE IF EXISTS memory_authority_decisions CASCADE")
            conn.exec_driver_sql(f'REVOKE USAGE ON SCHEMA public FROM "{runtime}"')
            conn.exec_driver_sql(f'DROP ROLE "{runtime}"')
            conn.exec_driver_sql(f'DROP ROLE "{migrator}"')
    engine.dispose()


def _seed(conn):
    conn.exec_driver_sql(
        "INSERT INTO memory_authority_decisions "
        "(id,tenant_id,user_id,agent_id,workspace_id,membership_id,"
        "membership_generation,workspace_authorization_version,workspace_epoch,"
        "actor_id,decision) VALUES "
        "('d-a','t-a','u-a',NULL,NULL,NULL,NULL,NULL,NULL,'u-a','allow'),"
        "('d-a-other','t-a','u-b',NULL,NULL,NULL,NULL,NULL,NULL,'u-b','allow'),"
        "('d-b','t-b','u-a',NULL,NULL,NULL,NULL,NULL,NULL,'u-a','allow'),"
        "('d-agent','t-a',NULL,'agent-a',NULL,NULL,NULL,NULL,NULL,'agent-a','allow'),"
        "('d-combined','t-a','u-a','agent-a',NULL,NULL,NULL,NULL,NULL,'u-a','allow'),"
        "('d-unowned','t-a',NULL,NULL,NULL,NULL,NULL,NULL,NULL,'legacy','legacy_unresolved'),"
        "('d-w1','t-a','u-c',NULL,'w-1','m-c',1,1,7,'u-c','allow'),"
        "('d-w1-a','t-a','u-a',NULL,'w-1','m-a',1,3,7,'u-a','allow'),"
        "('d-w2','t-a','u-a',NULL,'w-2','m-a-w2',1,1,2,'u-a','allow')"
    )
    conn.exec_driver_sql(
        "INSERT INTO workspaces VALUES ('w-1','t-a','active',7),('w-2','t-a','active',2)"
    )
    conn.exec_driver_sql(
        "INSERT INTO workspace_memberships VALUES "
        "('m-a','t-a','w-1','u-a',1,3,'active'),"
        "('m-c','t-a','w-1','u-c',1,1,'active'),"
        "('m-a-w2','t-a','w-2','u-a',1,1,'active')"
    )
    conn.exec_driver_sql(
        "INSERT INTO memory_episodic VALUES "
        "('own','t-a','u-a',NULL,'d-a'),"
        "('same-tenant-other','t-a','u-b',NULL,'d-a-other'),"
        "('cross-tenant','t-b','u-a',NULL,'d-b'),"
        "('agent-private','t-a',NULL,'agent-a','d-agent'),"
        "('combined-private','t-a','u-a','agent-a','d-combined'),"
        "('tenant-unowned','t-a',NULL,NULL,'d-unowned'),"
        "('shared-w1','t-a','u-c',NULL,'d-w1'),"
        "('shared-w2','t-a','u-a',NULL,'d-w2')"
    )


def _set_principal(conn, *, tenant: str, user: str, workspace: str = ""):
    conn.execute(sa.text("SELECT set_config('youtab.tenant_id', :v, true)"), {"v": tenant})
    conn.execute(sa.text("SELECT set_config('youtab.user_id', :v, true)"), {"v": user})
    conn.execute(sa.text("SELECT set_config('youtab.agent_id', '', true)"))
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', :v, true)"), {"v": workspace})


def _upgrade_as_migrator(conn, migrator: str) -> None:
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')
    assert conn.scalar(sa.text("SELECT current_user")) == migrator
    attributes = conn.execute(
        sa.text(
            "SELECT rolsuper, rolbypassrls, rolcreatedb, rolcreaterole "
            "FROM pg_roles WHERE rolname=current_user"
        )
    ).one()
    assert tuple(attributes) == (False, False, False, False)
    MIGRATION.upgrade()
    conn.exec_driver_sql("RESET ROLE")


def test_policy_denies_cross_scope_and_preserves_authorized_workspace(connection):
    conn, runtime, migrator, _maintenance = connection
    _seed(conn)
    _upgrade_as_migrator(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')

    _set_principal(conn, tenant="t-a", user="u-a")
    assert conn.scalars(sa.text("SELECT id FROM memory_episodic ORDER BY id")).all() == ["own"]

    _set_principal(conn, tenant="t-a", user="u-a", workspace="w-1")
    assert conn.scalars(sa.text("SELECT id FROM memory_episodic ORDER BY id")).all() == [
        "own",
        "shared-w1",
    ]
    # Same tenant but another user and another workspace remain absent.
    assert (
        conn.scalar(
            sa.text(
                "SELECT count(*) FROM memory_episodic WHERE id IN ('same-tenant-other','shared-w2')"
            )
        )
        == 0
    )
    assert (
        conn.execute(
            sa.text("UPDATE memory_episodic SET agent_id='tampered' WHERE id='same-tenant-other'")
        ).rowcount
        == 0
    )
    # A workspace member may read its author's shared row, but read authority
    # cannot select that row for UPDATE/DELETE or transfer ownership.
    assert (
        conn.execute(
            sa.text("UPDATE memory_episodic SET agent_id='borrowed' WHERE id='shared-w1'")
        ).rowcount
        == 0
    )
    assert (
        conn.execute(
            sa.text("UPDATE memory_episodic SET user_id='u-a' WHERE id='shared-w1'")
        ).rowcount
        == 0
    )
    assert conn.execute(sa.text("DELETE FROM memory_episodic WHERE id='shared-w1'")).rowcount == 0
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(
            sa.text("INSERT INTO memory_episodic VALUES ('forged','t-a','u-b',NULL,'d-a-other')")
        )
    savepoint.rollback()
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(
            sa.text(
                "INSERT INTO memory_episodic VALUES "
                "('forged-decision','t-a','u-a',NULL,'d-a-other')"
            )
        )
    savepoint.rollback()
    # Workspace membership grants read access to shared Memory, but cannot be
    # borrowed to create data under another principal's authority decision.
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(
            sa.text("INSERT INTO memory_episodic VALUES ('forged-shared','t-a','u-a',NULL,'d-w1')")
        )
    savepoint.rollback()
    conn.execute(
        sa.text(
            "INSERT INTO memory_episodic VALUES " "('authorized-shared','t-a','u-a',NULL,'d-w1-a')"
        )
    )
    assert (
        conn.scalar(sa.text("SELECT count(*) FROM memory_episodic WHERE id='authorized-shared'"))
        == 1
    )
    assert (
        conn.execute(
            sa.text("UPDATE memory_episodic SET agent_id=NULL WHERE id='authorized-shared'")
        ).rowcount
        == 1
    )
    assert (
        conn.execute(sa.text("DELETE FROM memory_episodic WHERE id='authorized-shared'")).rowcount
        == 1
    )

    _set_principal(conn, tenant="t-b", user="u-a")
    assert conn.scalars(sa.text("SELECT id FROM memory_episodic ORDER BY id")).all() == [
        "cross-tenant"
    ]

    conn.execute(sa.text("SELECT set_config('youtab.tenant_id', 't-a', true)"))
    conn.execute(sa.text("SELECT set_config('youtab.user_id', '', true)"))
    conn.execute(sa.text("SELECT set_config('youtab.agent_id', 'agent-a', true)"))
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', '', true)"))
    assert conn.scalars(sa.text("SELECT id FROM memory_episodic ORDER BY id")).all() == [
        "agent-private"
    ]
    conn.execute(sa.text("SELECT set_config('youtab.user_id', 'u-a', true)"))
    assert conn.scalars(sa.text("SELECT id FROM memory_episodic ORDER BY id")).all() == [
        "agent-private",
        "combined-private",
        "own",
    ]

    conn.execute(sa.text("SELECT set_config('youtab.user_id', '', true)"))
    conn.execute(sa.text("SELECT set_config('youtab.agent_id', '', true)"))
    assert conn.scalars(sa.text("SELECT id FROM memory_episodic ORDER BY id")).all() == [
        "tenant-unowned"
    ]


def test_canonical_and_authority_policies_are_operation_specific(connection):
    conn, _runtime, migrator, _maintenance = connection
    _upgrade_as_migrator(conn, migrator)
    assert (
        conn.scalars(
            sa.text(
                "SELECT tablename FROM pg_policies " "WHERE tablename = ANY(:tables) AND cmd='ALL'"
            ),
            {"tables": [*TABLES, "memory_authority_decisions"]},
        ).all()
        == []
    )


def test_authority_decisions_deny_cross_user_and_forged_inserts(connection):
    conn, runtime, migrator, _maintenance = connection
    _seed(conn)
    _upgrade_as_migrator(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')

    _set_principal(conn, tenant="t-a", user="u-a")
    assert conn.scalars(sa.text("SELECT id FROM memory_authority_decisions ORDER BY id")).all() == [
        "d-a"
    ]
    assert (
        conn.scalar(sa.text("SELECT count(*) FROM memory_authority_decisions WHERE id='d-a-other'"))
        == 0
    )
    _set_principal(conn, tenant="t-a", user="u-a", workspace="w-1")

    insert = sa.text(
        "INSERT INTO memory_authority_decisions "
        "(id,tenant_id,user_id,agent_id,workspace_id,membership_id,"
        "membership_generation,workspace_authorization_version,workspace_epoch,"
        "actor_id,decision) VALUES "
        "(:id,'t-a',:user,NULL,:workspace,:membership,:generation,:version,:epoch,"
        ":actor,'allow')"
    )
    for values in (
        # Same-tenant user B cannot be named by user A.
        {
            "id": "forged-user",
            "user": "u-b",
            "workspace": None,
            "membership": None,
            "generation": None,
            "version": None,
            "epoch": None,
            "actor": "u-b",
        },
        # A real membership belonging to user C cannot be borrowed by user A.
        {
            "id": "forged-membership",
            "user": "u-a",
            "workspace": "w-1",
            "membership": "m-c",
            "generation": 1,
            "version": 1,
            "epoch": 7,
            "actor": "u-a",
        },
    ):
        savepoint = conn.begin_nested()
        with pytest.raises(sa.exc.DBAPIError):
            conn.execute(insert, values)
        savepoint.rollback()

    conn.execute(
        insert,
        {
            "id": "authorized-workspace-decision",
            "user": "u-a",
            "workspace": "w-1",
            "membership": "m-a",
            "generation": 1,
            "version": 3,
            "epoch": 7,
            "actor": "u-a",
        },
    )
    assert (
        conn.scalar(
            sa.text(
                "SELECT count(*) FROM memory_authority_decisions "
                "WHERE id='authorized-workspace-decision'"
            )
        )
        == 1
    )


def test_authority_workspace_read_requires_current_and_fresh_authority(connection):
    conn, runtime, migrator, _maintenance = connection
    _seed(conn)
    _upgrade_as_migrator(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')
    _set_principal(conn, tenant="t-a", user="u-a", workspace="w-1")

    # User A may read user C's evidence only because both are current members
    # of the same active Workspace and the decision's authority stamp is fresh.
    assert (
        conn.scalar(sa.text("SELECT count(*) FROM memory_authority_decisions WHERE id='d-w1'")) == 1
    )

    conn.exec_driver_sql("RESET ROLE")
    conn.execute(sa.text("UPDATE workspace_memberships SET state='revoked' WHERE id='m-a'"))
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')
    _set_principal(conn, tenant="t-a", user="u-a", workspace="w-1")
    assert (
        conn.scalar(sa.text("SELECT count(*) FROM memory_authority_decisions WHERE id='d-w1'")) == 0
    )

    conn.exec_driver_sql("RESET ROLE")
    conn.execute(
        sa.text("UPDATE workspace_memberships SET state='active', generation=2 WHERE id='m-a'")
    )
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')
    _set_principal(conn, tenant="t-a", user="u-a", workspace="w-1")
    assert (
        conn.scalar(sa.text("SELECT count(*) FROM memory_authority_decisions WHERE id='d-w1-a'"))
        == 0
    )


def test_authority_missing_context_fails_closed_and_maintenance_is_read_only(connection):
    conn, runtime, migrator, maintenance = connection
    _seed(conn)
    _upgrade_as_migrator(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')
    assert conn.scalar(sa.text("SELECT count(*) FROM memory_authority_decisions")) == 0

    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(
            sa.text(
                "INSERT INTO memory_authority_decisions "
                "(id,tenant_id,user_id,actor_id,decision) "
                "VALUES ('missing-context','t-a','u-a','u-a','allow')"
            )
        )
    savepoint.rollback()

    conn.exec_driver_sql("RESET ROLE")
    conn.exec_driver_sql(f'SET ROLE "{maintenance}"')
    assert conn.scalar(sa.text("SELECT count(*) FROM memory_authority_decisions")) == 9
    assert (
        conn.execute(
            sa.text("UPDATE memory_authority_decisions SET actor_id='rewritten' WHERE id='d-a'")
        ).rowcount
        == 0
    )
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(
            sa.text(
                "INSERT INTO memory_authority_decisions "
                "(id,tenant_id,user_id,actor_id,decision) "
                "VALUES ('maintenance-forgery','t-a','u-a','u-a','allow')"
            )
        )
    savepoint.rollback()


def test_authority_policy_graph_never_queries_canonical_memory(connection):
    conn, _runtime, migrator, _maintenance = connection
    _upgrade_as_migrator(conn, migrator)
    definitions = conn.execute(
        sa.text(
            "SELECT COALESCE(qual, '') || ' ' || COALESCE(with_check, '') "
            "FROM pg_policies WHERE tablename='memory_authority_decisions'"
        )
    ).scalars()
    policy_sql = " ".join(definitions)
    assert "workspace_memberships" in policy_sql
    assert "workspaces" in policy_sql
    for canonical_table in TABLES:
        assert canonical_table not in policy_sql


def test_runtime_cannot_bypass_but_maintenance_and_migrator_are_separated(connection):
    conn, runtime, migrator, maintenance = connection
    _seed(conn)
    _upgrade_as_migrator(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')
    assert (
        conn.scalar(sa.text("SELECT rolbypassrls FROM pg_roles WHERE rolname=current_user"))
        is False
    )
    assert conn.scalar(sa.text("SELECT count(*) FROM memory_episodic")) == 0

    # FORCE RLS constrains the real table owner/migrator too; ownership is not
    # an implicit policy branch.
    conn.exec_driver_sql("RESET ROLE")
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')
    assert conn.scalar(sa.text("SELECT current_user")) == migrator
    assert conn.scalar(sa.text("SELECT count(*) FROM memory_episodic")) == 0
    _set_principal(conn, tenant="t-a", user="u-a")
    assert conn.scalars(sa.text("SELECT id FROM memory_episodic ORDER BY id")).all() == ["own"]

    conn.exec_driver_sql("RESET ROLE")
    conn.exec_driver_sql(f'SET ROLE "{maintenance}"')
    assert (
        conn.scalar(sa.text("SELECT rolbypassrls FROM pg_roles WHERE rolname=current_user"))
        is False
    )
    assert conn.scalar(sa.text("SELECT count(*) FROM memory_episodic")) == 8
    assert conn.scalar(sa.text("SELECT current_user")) == maintenance
    assert (
        conn.scalar(
            sa.text(
                "SELECT count(*) FROM pg_auth_members m JOIN pg_roles member ON member.oid=m.member "
                "JOIN pg_roles granted ON granted.oid=m.roleid "
                "WHERE member.rolname=:role OR granted.rolname=:role"
            ),
            {"role": maintenance},
        )
        == 0
    )

    # The relation-owning migration identity remains operational without being
    # granted membership in the maintenance role as an execution shortcut.
    conn.exec_driver_sql("RESET ROLE")
    assert (
        conn.scalar(
            sa.text(
                "SELECT EXISTS (SELECT 1 FROM pg_auth_members m "
                "JOIN pg_roles granted ON granted.oid=m.roleid "
                "JOIN pg_roles member ON member.oid=m.member "
                "WHERE granted.rolname='youtab_memory_maintenance' "
                "AND member.rolname=current_user)"
            )
        )
        is False
    )
    assert conn.scalar(sa.text("SELECT count(*) FROM memory_episodic")) == 8


def test_upgrade_downgrade_reupgrade_is_reversible(connection):
    conn, _runtime, migrator, _maintenance = connection
    _upgrade_as_migrator(conn, migrator)
    assert (
        conn.scalar(
            sa.text(
                "SELECT relrowsecurity AND relforcerowsecurity FROM pg_class WHERE oid='memory_episodic'::regclass"
            )
        )
        is True
    )
    assert (
        conn.scalar(
            sa.text(
                "SELECT relrowsecurity AND relforcerowsecurity FROM pg_class "
                "WHERE oid='memory_authority_decisions'::regclass"
            )
        )
        is True
    )
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')
    MIGRATION.downgrade()
    conn.exec_driver_sql("RESET ROLE")
    assert (
        conn.scalar(
            sa.text(
                "SELECT relrowsecurity OR relforcerowsecurity FROM pg_class WHERE oid='memory_episodic'::regclass"
            )
        )
        is False
    )
    assert (
        conn.scalar(
            sa.text(
                "SELECT relrowsecurity OR relforcerowsecurity FROM pg_class "
                "WHERE oid='memory_authority_decisions'::regclass"
            )
        )
        is False
    )
    _upgrade_as_migrator(conn, migrator)
    assert (
        conn.scalar(sa.text("SELECT count(*) FROM pg_policies WHERE tablename='memory_episodic'"))
        == 8
    )
    assert (
        conn.scalar(
            sa.text(
                "SELECT count(*) FROM pg_policies WHERE policyname IN "
                "('memory_authority_decisions_principal_read',"
                "'memory_authority_decisions_principal_insert',"
                "'memory_authority_decisions_maintenance_read')"
            )
        )
        == 3
    )


def test_populated_downgrade_refuses_without_exposing_memory(connection):
    conn, _runtime, migrator, maintenance = connection
    _upgrade_as_migrator(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{maintenance}"')
    conn.execute(
        sa.text(
            "INSERT INTO memory_episodic "
            "(id, tenant_id, user_id, agent_id, authority_decision_id) "
            "VALUES ('protected', 'tenant-a', 'user-a', NULL, 'decision-a')"
        )
    )
    conn.exec_driver_sql("RESET ROLE")
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')

    savepoint = conn.begin_nested()
    with pytest.raises(RuntimeError, match="protected Memory or authority evidence exists"):
        MIGRATION.downgrade()
    savepoint.rollback()
    conn.exec_driver_sql("RESET ROLE")

    assert (
        conn.scalar(
            sa.text(
                "SELECT relrowsecurity AND relforcerowsecurity FROM pg_class "
                "WHERE oid='memory_episodic'::regclass"
            )
        )
        is True
    )
    assert (
        conn.scalar(sa.text("SELECT count(*) FROM pg_policies WHERE tablename='memory_episodic'"))
        == 8
    )
    conn.exec_driver_sql(f'SET ROLE "{maintenance}"')
    assert conn.scalar(sa.text("SELECT count(*) FROM memory_episodic")) == 1


def test_authority_only_populated_downgrade_refuses_transactionally(connection):
    conn, _runtime, migrator, maintenance = connection
    conn.execute(
        sa.text(
            "INSERT INTO memory_authority_decisions "
            "(id,tenant_id,user_id,actor_id,decision) "
            "VALUES ('retained-authority','tenant-a','user-a','user-a','allow')"
        )
    )
    _upgrade_as_migrator(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')

    savepoint = conn.begin_nested()
    with pytest.raises(
        RuntimeError,
        match="authority evidence exists in memory_authority_decisions",
    ):
        MIGRATION.downgrade()
    savepoint.rollback()
    conn.exec_driver_sql("RESET ROLE")

    # The failed downgrade is one transaction: FORCE RLS and all policies are
    # restored together, so no serving session observes the retained evidence.
    assert (
        conn.scalar(
            sa.text(
                "SELECT relrowsecurity AND relforcerowsecurity FROM pg_class "
                "WHERE oid='memory_authority_decisions'::regclass"
            )
        )
        is True
    )
    assert (
        conn.scalar(
            sa.text(
                "SELECT count(*) FROM pg_policies WHERE tablename=" "'memory_authority_decisions'"
            )
        )
        == 3
    )
    conn.exec_driver_sql(f'SET ROLE "{maintenance}"')
    assert conn.scalars(sa.text("SELECT id FROM memory_authority_decisions")).all() == [
        "retained-authority"
    ]


def test_principal_context_is_transaction_local_and_does_not_leak_to_pool():
    engine = sa.create_engine(os.environ["TEST_DATABASE_URL"], pool_size=1, max_overflow=0)
    with engine.connect() as conn:
        transaction = conn.begin()
        session = Session(bind=conn)
        apply_database_principal(
            session,
            DatabasePrincipalContext(
                tenant_id="tenant-local",
                user_id="user-local",
                workspace_id="workspace-local",
            ),
        )
        assert (
            conn.scalar(sa.text("SELECT current_setting('youtab.user_id', true)")) == "user-local"
        )
        transaction.commit()
    with engine.connect() as conn:
        assert conn.scalar(sa.text("SELECT current_setting('youtab.user_id', true)")) == ""
    engine.dispose()
