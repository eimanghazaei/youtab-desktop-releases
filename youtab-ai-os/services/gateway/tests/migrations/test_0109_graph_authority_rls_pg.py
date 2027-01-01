"""Real PostgreSQL proof for principal-aware Knowledge Fabric RLS."""

from __future__ import annotations

import importlib.util
import os
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from app.db.principal_context import DatabasePrincipalContext, apply_database_principal
from app.knowledge.db_authority import apply_knowledge_principal
from app.knowledge.domains import DomainOwnerType, KnowledgeDomainScope
from sqlalchemy.orm import Session

_GATEWAY = Path(__file__).resolve().parents[2]
_PATH = _GATEWAY / "alembic" / "versions" / "0109_graph_authority_rls.py"
_SPEC = importlib.util.spec_from_file_location("_migration_0109_graph_authority", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
MIGRATION = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MIGRATION)

TABLES = (
    "knowledge_domain",
    "knowledge_sharing_grant",
    "knowledge_graph_node",
    "knowledge_graph_edge",
    "knowledge_sync_event",
    "knowledge_audit_event",
)


def test_revision_is_in_the_single_head_chain_after_agent_sessions() -> None:
    assert MIGRATION.revision == "0109_graph_authority_rls"
    assert MIGRATION.down_revision == "0108_agent_session_runs"
    scripts = ScriptDirectory(str(_GATEWAY / "alembic"))
    heads = scripts.get_heads()
    assert len(heads) == 1
    assert MIGRATION.revision in {revision.revision for revision in scripts.walk_revisions()}


def test_full_knowledge_principal_context_is_transaction_local_on_postgresql() -> None:
    if not os.getenv("TEST_DATABASE_URL", "").startswith("postgresql"):
        pytest.skip("TEST_DATABASE_URL must name disposable PostgreSQL")
    engine = sa.create_engine(os.environ["TEST_DATABASE_URL"])
    with Session(engine) as session:
        apply_database_principal(
            session,
            DatabasePrincipalContext(
                tenant_id="tenant-context",
                owner_type="agent",
                organization_id="org-context",
                user_id="user-context",
                project_id="project-context",
                agent_id="agent-context",
            ),
        )
        assert session.execute(
            sa.text(
                "SELECT current_setting('youtab.tenant_id', true), "
                "current_setting('youtab.owner_type', true), "
                "current_setting('youtab.organization_id', true), "
                "current_setting('youtab.user_id', true), "
                "current_setting('youtab.project_id', true), "
                "current_setting('youtab.agent_id', true)"
            )
        ).one() == (
            "tenant-context",
            "agent",
            "org-context",
            "user-context",
            "project-context",
            "agent-context",
        )
        session.commit()
        assert session.scalar(sa.text("SELECT current_setting('youtab.project_id', true)")) == ""
    engine.dispose()


@pytest.fixture()
def authority_db():
    if not os.getenv("TEST_DATABASE_URL", "").startswith("postgresql"):
        pytest.skip("TEST_DATABASE_URL must name disposable PostgreSQL")
    engine = sa.create_engine(os.environ["TEST_DATABASE_URL"])
    suffix = uuid.uuid4().hex[:10]
    schema = f"graph_authority_{suffix}"
    runtime = f"graph_runtime_{suffix}"
    migrator = f"graph_migrator_{suffix}"
    with engine.begin() as conn:
        conn.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
        conn.exec_driver_sql(f'SET LOCAL search_path TO "{schema}", public')
        conn.exec_driver_sql(f'CREATE ROLE "{runtime}" NOLOGIN NOSUPERUSER NOBYPASSRLS')
        conn.exec_driver_sql(f'CREATE ROLE "{migrator}" NOLOGIN NOSUPERUSER NOBYPASSRLS')
        conn.exec_driver_sql(f'GRANT USAGE ON SCHEMA "{schema}" TO "{runtime}"')
        conn.exec_driver_sql(f'GRANT USAGE, CREATE ON SCHEMA "{schema}" TO "{migrator}"')
        _create_tables(conn)
        _seed_rows(conn)
        for table in TABLES:
            conn.exec_driver_sql(f'ALTER TABLE {table} OWNER TO "{migrator}"')
        conn.exec_driver_sql(
            f"GRANT SELECT, INSERT, UPDATE ON knowledge_domain, "
            f'knowledge_sharing_grant, knowledge_sync_event TO "{runtime}"'
        )
        conn.exec_driver_sql(
            f"GRANT SELECT, INSERT, DELETE ON knowledge_graph_node, "
            f'knowledge_graph_edge TO "{runtime}"'
        )
        conn.exec_driver_sql(f'GRANT SELECT, INSERT ON knowledge_audit_event TO "{runtime}"')
        for sequence in (
            "knowledge_sharing_grant_id_seq",
            "knowledge_graph_node_id_seq",
            "knowledge_graph_edge_id_seq",
            "knowledge_sync_event_id_seq",
            "knowledge_audit_event_id_seq",
        ):
            conn.exec_driver_sql(f'GRANT USAGE, SELECT ON {sequence} TO "{runtime}"')
        context = MigrationContext.configure(conn)
        previous = MIGRATION.op
        MIGRATION.op = Operations(context)
        try:
            yield conn, runtime, migrator
        finally:
            MIGRATION.op = previous
            conn.exec_driver_sql("RESET ROLE")
            conn.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
            conn.exec_driver_sql(f'DROP ROLE "{runtime}"')
            conn.exec_driver_sql(f'DROP ROLE "{migrator}"')
    engine.dispose()


def _create_tables(conn: sa.Connection) -> None:
    conn.exec_driver_sql(
        "CREATE TABLE knowledge_domain ("
        "domain_id text PRIMARY KEY, owner_type text NOT NULL, tenant_id text NOT NULL, "
        "organization_id text, user_id text, project_id text, agent_id text, "
        "graph_namespace text NOT NULL, vector_namespace text NOT NULL, sharing_scope text NOT NULL, "
        "lifecycle_state text NOT NULL)"
    )
    conn.exec_driver_sql(
        "CREATE TABLE knowledge_sharing_grant ("
        "id serial PRIMARY KEY, grant_id text UNIQUE NOT NULL, source_domain_id text NOT NULL, "
        "tenant_id text NOT NULL, scope text NOT NULL, grantee_agent_id text, "
        "grantee_project_id text, revoked_at timestamptz)"
    )
    conn.exec_driver_sql(
        "CREATE TABLE knowledge_graph_node ("
        "id serial PRIMARY KEY, graph_namespace text NOT NULL, tenant_id text NOT NULL, "
        "domain_id text NOT NULL, node_key text NOT NULL)"
    )
    conn.exec_driver_sql(
        "CREATE TABLE knowledge_graph_edge ("
        "id serial PRIMARY KEY, graph_namespace text NOT NULL, tenant_id text NOT NULL, "
        "domain_id text NOT NULL, edge_key text NOT NULL)"
    )
    conn.exec_driver_sql(
        "CREATE TABLE knowledge_sync_event ("
        "id serial PRIMARY KEY, event_id text NOT NULL, idempotency_key text NOT NULL, "
        "tenant_id text NOT NULL, "
        "origin_domain_id text NOT NULL, current_domain_id text NOT NULL, "
        "source_hash text NOT NULL, state text NOT NULL)"
    )
    conn.exec_driver_sql(
        "CREATE TABLE knowledge_audit_event ("
        "id serial PRIMARY KEY, audit_id text NOT NULL, tenant_id text NOT NULL, "
        "actor_owner_type text, actor_agent_id text, actor_user_id text, "
        "source_domain_id text, decision text NOT NULL)"
    )


def _seed_rows(conn: sa.Connection) -> None:
    conn.exec_driver_sql(
        "INSERT INTO knowledge_domain VALUES "
        "('a','agent','tenant','org','user-1','project-1','agent-a','ga','va',"
        "'selected_agents','active'),"
        "('b','agent','tenant','org','user-1','project-1','agent-b','gb','vb','private','active'),"
        "('c','agent','tenant','org','user-2','project-1','agent-c','gc','vc','private','active'),"
        "('p','agent','tenant','org','user-1','project-1','agent-p','gp','vp','project','active'),"
        "('d','agent','tenant','org','user-1','project-2','agent-d','gd','vd','private','active'),"
        "('u1','owner_memory','tenant','org','user-1',NULL,NULL,'gu1','vu1','private','active'),"
        "('u2','owner_memory','tenant','org','user-2',NULL,NULL,'gu2','vu2','private','active')"
    )
    conn.exec_driver_sql(
        "INSERT INTO knowledge_sharing_grant "
        "(grant_id,source_domain_id,tenant_id,scope,grantee_agent_id,grantee_project_id) "
        "VALUES ('grant-agent','a','tenant','selected_agents','agent-b',NULL),"
        "('grant-project','p','tenant','project',NULL,'project-2')"
    )
    for domain, namespace in (
        ("a", "ga"),
        ("b", "gb"),
        ("c", "gc"),
        ("p", "gp"),
        ("d", "gd"),
        ("u1", "gu1"),
        ("u2", "gu2"),
    ):
        conn.execute(
            sa.text(
                "INSERT INTO knowledge_graph_node "
                "(graph_namespace,tenant_id,domain_id,node_key) "
                "VALUES (:ns,'tenant',:domain,:key)"
            ),
            {"ns": namespace, "domain": domain, "key": f"node-{domain}"},
        )
        conn.execute(
            sa.text(
                "INSERT INTO knowledge_graph_edge "
                "(graph_namespace,tenant_id,domain_id,edge_key) "
                "VALUES (:ns,'tenant',:domain,:key)"
            ),
            {"ns": namespace, "domain": domain, "key": f"edge-{domain}"},
        )
    conn.exec_driver_sql(
        "INSERT INTO knowledge_sync_event "
        "(event_id,idempotency_key,tenant_id,origin_domain_id,current_domain_id,source_hash,state) "
        "VALUES ('sync-a-b','idem-a-b','tenant','a','b','hash-a-b','pending'),"
        "('sync-c','idem-c','tenant','c','c','hash-c','pending')"
    )
    conn.exec_driver_sql(
        "INSERT INTO knowledge_audit_event "
        "(audit_id,tenant_id,actor_owner_type,actor_agent_id,actor_user_id,"
        "source_domain_id,decision) "
        "VALUES ('audit-a','tenant','agent','agent-a','user-1','a','allow'),"
        "('audit-c','tenant','agent','agent-c','user-2','c','allow')"
    )


def _upgrade(conn: sa.Connection, migrator: str) -> None:
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')
    assert tuple(
        conn.execute(
            sa.text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname=current_user")
        ).one()
    ) == (False, False)
    MIGRATION.upgrade()
    conn.exec_driver_sql("RESET ROLE")


def _principal(
    conn: sa.Connection,
    *,
    owner_type: str = "",
    user: str = "",
    project: str = "",
    agent: str = "",
    tenant: str = "tenant",
) -> None:
    values = {
        "tenant_id": tenant,
        "owner_type": owner_type,
        "organization_id": "org" if owner_type else "",
        "user_id": user,
        "project_id": project,
        "agent_id": agent,
        "workspace_id": "",
    }
    for key, value in values.items():
        conn.execute(
            sa.text("SELECT set_config(:name, :value, true)"),
            {"name": f"youtab.{key}", "value": value},
        )


def _domains(conn: sa.Connection) -> set[str]:
    return set(conn.scalars(sa.text("SELECT domain_id FROM knowledge_domain")))


def _nodes(conn: sa.Connection) -> set[str]:
    return set(conn.scalars(sa.text("SELECT domain_id FROM knowledge_graph_node")))


def test_all_six_tables_force_rls_and_no_context_denies(authority_db) -> None:
    conn, runtime, migrator = authority_db
    _upgrade(conn, migrator)
    flags = conn.execute(
        sa.text(
            "SELECT relname, relrowsecurity, relforcerowsecurity FROM pg_class "
            "WHERE relnamespace=current_schema()::regnamespace AND relname=ANY(:tables) "
            "ORDER BY relname"
        ),
        {"tables": list(TABLES)},
    ).all()
    assert flags == sorted((table, True, True) for table in TABLES)
    assert tuple(
        conn.execute(
            sa.text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname=:runtime"),
            {"runtime": runtime},
        ).one()
    ) == (False, False)
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')
    _principal(conn, tenant="", owner_type="")
    for table in TABLES:
        assert conn.scalar(sa.text(f"SELECT count(*) FROM {table}")) == 0


def test_exact_owner_and_live_grants_preserve_federation(authority_db) -> None:
    conn, runtime, migrator = authority_db
    _upgrade(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')

    _principal(conn, owner_type="agent", user="user-1", project="project-1", agent="agent-a")
    assert _domains(conn) == {"a"}
    assert _nodes(conn) == {"a"}
    assert set(conn.scalars(sa.text("SELECT grant_id FROM knowledge_sharing_grant"))) == {
        "grant-agent"
    }

    _principal(conn, owner_type="agent", user="user-1", project="project-1", agent="agent-b")
    assert _domains(conn) == {"a", "b"}
    assert _nodes(conn) == {"a", "b"}
    assert set(conn.scalars(sa.text("SELECT event_id FROM knowledge_sync_event"))) == {"sync-a-b"}
    assert set(conn.scalars(sa.text("SELECT audit_id FROM knowledge_audit_event"))) == set()

    _principal(conn, owner_type="agent", user="user-1", project="project-1", agent="agent-a")
    assert set(conn.scalars(sa.text("SELECT audit_id FROM knowledge_audit_event"))) == {"audit-a"}
    conn.execute(
        sa.text(
            "UPDATE knowledge_sharing_grant SET revoked_at=now() " "WHERE grant_id='grant-agent'"
        )
    )
    _principal(conn, owner_type="agent", user="user-1", project="project-1", agent="agent-b")
    assert _domains(conn) == {"b"}
    assert _nodes(conn) == {"b"}


def test_same_tenant_cross_user_project_and_agent_are_denied(authority_db) -> None:
    conn, runtime, migrator = authority_db
    _upgrade(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')

    _principal(conn, owner_type="agent", user="user-2", project="project-1", agent="agent-b")
    assert _domains(conn) == set()
    assert _nodes(conn) == set()

    _principal(conn, owner_type="agent", user="user-1", project="project-2", agent="agent-b")
    assert _domains(conn) == {"p"}
    assert _nodes(conn) == {"p"}

    _principal(conn, owner_type="agent", user="user-1", project="project-1", agent="agent-x")
    assert _domains(conn) == set()
    assert _nodes(conn) == set()

    _principal(conn, owner_type="owner_memory", user="user-1")
    assert _domains(conn) == {"u1"}
    assert _nodes(conn) == {"u1"}


def test_application_binding_runs_under_nobypassrls_and_target_cannot_escalate(
    authority_db,
) -> None:
    conn, runtime, migrator = authority_db
    _upgrade(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')
    session = Session(bind=conn, join_transaction_mode="create_savepoint")
    try:
        apply_knowledge_principal(
            session,
            KnowledgeDomainScope(
                owner_type=DomainOwnerType.AGENT,
                tenant_id="tenant",
                organization_id="org",
                user_id="user-1",
                project_id="project-1",
                agent_id="agent-b",
            ),
        )
        assert set(session.scalars(sa.text("SELECT domain_id FROM knowledge_domain"))) == {
            "a",
            "b",
        }
        # A forged target predicate cannot widen the transaction authority to
        # another same-tenant user/Agent domain.
        assert (
            session.scalar(sa.text("SELECT domain_id FROM knowledge_domain WHERE domain_id='c'"))
            is None
        )
        assert tuple(
            session.execute(
                sa.text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname=current_user")
            ).one()
        ) == (False, False)
    finally:
        session.close()


def test_mutations_bind_to_owner_and_audit_is_append_only(authority_db) -> None:
    conn, runtime, migrator = authority_db
    _upgrade(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')
    _principal(conn, owner_type="agent", user="user-1", project="project-1", agent="agent-b")
    conn.execute(
        sa.text(
            "INSERT INTO knowledge_graph_node "
            "(graph_namespace,tenant_id,domain_id,node_key) "
            "VALUES ('gb','tenant','b','node-b-new')"
        )
    )
    conn.execute(
        sa.text("UPDATE knowledge_domain SET lifecycle_state='inactive' WHERE domain_id='b'")
    )
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(
            sa.text("UPDATE knowledge_domain SET graph_namespace='forged' WHERE domain_id='b'")
        )
    savepoint.rollback()
    conn.execute(
        sa.text("UPDATE knowledge_domain SET lifecycle_state='active' WHERE domain_id='b'")
    )
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(
            sa.text(
                "INSERT INTO knowledge_graph_node "
                "(graph_namespace,tenant_id,domain_id,node_key) "
                "VALUES ('ga','tenant','a','forged')"
            )
        )
    savepoint.rollback()
    conn.execute(
        sa.text(
            "INSERT INTO knowledge_audit_event "
            "(audit_id,tenant_id,actor_owner_type,actor_agent_id,actor_user_id,"
            "source_domain_id,decision) "
            "VALUES ('audit-b','tenant','agent','agent-b','user-1','a','deny')"
        )
    )
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(sa.text("UPDATE knowledge_audit_event SET decision='ok'"))
    savepoint.rollback()
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(sa.text("DELETE FROM knowledge_audit_event"))
    savepoint.rollback()


def test_sync_source_owner_can_checkpoint_cross_domain_but_unrelated_actor_cannot(
    authority_db,
) -> None:
    conn, runtime, migrator = authority_db
    _upgrade(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')

    _principal(conn, owner_type="agent", user="user-1", project="project-1", agent="agent-b")
    conn.execute(
        sa.text(
            "INSERT INTO knowledge_sync_event "
            "(event_id,idempotency_key,tenant_id,origin_domain_id,current_domain_id,source_hash,state) "
            "VALUES ('sync-b-a-new','idem-b-a-new','tenant','b','a','hash-b-a','pending')"
        )
    )
    assert (
        conn.scalar(sa.text("SELECT state FROM knowledge_sync_event WHERE event_id='sync-b-a-new'"))
        == "pending"
    )
    conn.execute(
        sa.text("UPDATE knowledge_sync_event SET state='applied' WHERE event_id='sync-b-a-new'")
    )
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(
            sa.text(
                "UPDATE knowledge_sync_event SET origin_domain_id='a' "
                "WHERE event_id='sync-b-a-new'"
            )
        )
    savepoint.rollback()

    _principal(conn, owner_type="agent", user="user-1", project="project-1", agent="agent-a")
    result = conn.execute(
        sa.text("UPDATE knowledge_sync_event SET state='failed' WHERE event_id='sync-b-a-new'")
    )
    assert result.rowcount == 0
    assert (
        conn.scalar(sa.text("SELECT state FROM knowledge_sync_event WHERE event_id='sync-b-a-new'"))
        == "applied"
    )

    _principal(conn, owner_type="agent", user="user-2", project="project-1", agent="agent-c")
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(
            sa.text(
                "INSERT INTO knowledge_sync_event "
                "(event_id,idempotency_key,tenant_id,origin_domain_id,current_domain_id,source_hash,state) "
                "VALUES ('forged-sync','forged-idem','tenant','b','a','forged-hash','pending')"
            )
        )
    savepoint.rollback()


def test_downgrade_and_reupgrade_preserve_all_rows(authority_db) -> None:
    conn, _runtime, migrator = authority_db
    before = {table: conn.scalar(sa.text(f"SELECT count(*) FROM {table}")) for table in TABLES}
    _upgrade(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')
    MIGRATION.downgrade()
    conn.exec_driver_sql("RESET ROLE")
    after = {table: conn.scalar(sa.text(f"SELECT count(*) FROM {table}")) for table in TABLES}
    assert after == before
    _upgrade(conn, migrator)
    final = {table: conn.scalar(sa.text(f"SELECT count(*) FROM {table}")) for table in TABLES}
    assert final == before
