"""Real PostgreSQL proof for linked Memory direct-SQL isolation."""

from __future__ import annotations

import importlib.util
import os
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

pytestmark = pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL", "").startswith("postgresql"),
    reason="TEST_DATABASE_URL must name disposable PostgreSQL",
)

PATH = Path(__file__).resolve().parents[2] / "alembic/versions/0097_linked_memory_rls.py"
SPEC = importlib.util.spec_from_file_location("migration_0097_pg", PATH)
assert SPEC and SPEC.loader
MIGRATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MIGRATION)

CANONICAL = (
    "memory_episodic",
    "memory_reflective",
    "memory_short_term",
    "memory_semantic",
    "memory_procedural",
)
LINKED_DDL = {
    "memory_preference": "id text, tenant_id text, user_id text",
    "memory_emotional_contextual": "id text, tenant_id text, user_id text",
    "memory_supersession": "id text, tenant_id text, user_id text, workspace_id text",
    "memory_graph_projection": (
        "id text, tenant_id text, user_id text, workspace_id text, authority_decision_id text"
    ),
    "memory_consolidation_cursor": (
        "id text, tenant_id text, user_id text, workspace_id text, authority_decision_id text"
    ),
    "memory_reflection_grant_consumptions": (
        "id text, tenant_id text, user_id text, workspace_id text"
    ),
    "memory_embedding_identity": ("id text, object_id text, object_kind text, tenant_id text"),
    "memory_artifact": "id text, memory_id text, tenant_id text",
    "memory_engineering": "id text, memory_id text, tenant_id text",
    "memory_temporal": "id text, memory_id text, tenant_id text",
    "memory_project_assignment": "id text, memory_id text, tenant_id text",
    "memory_lineage_edge": "id text, source_id text, consumer_id text, tenant_id text",
    "memory_reflection_link": (
        "id text, source_memory_id text, reflection_id text, tenant_id text"
    ),
    "memory_entities": "id text, tenant_id text, name text",
    "memory_relational_evolution": (
        "id text, tenant_id text, subject_entity_id text, object_entity_id text"
    ),
    "memory_consolidation_provenance": (
        "id text, tenant_id text, target_kind text, target_id text, "
        "source_kind text, source_id text"
    ),
    "memory_learning_stage": "id text, tenant_id text, memory_kind text, memory_id text",
    "memory_audit": "id text, tenant_id text, authority_decision_id text",
    "memory_outbox": "id text, tenant_id text, authority_decision_id text",
    "memory_compaction_audit": "id text",
    "memory_embedding_reindex_cursor": "id text",
    "memory_legacy_backfill_state": "id text",
    "memory_legacy_ownership_quarantine": "id text",
    "memory_records": "id text, user_id text, message text, response text",
}


@pytest.fixture()
def pg():
    engine = sa.create_engine(os.environ["TEST_DATABASE_URL"])
    suffix = uuid.uuid4().hex[:10]
    runtime = "youtab_app_runtime"
    maintenance = "youtab_memory_maintenance"
    conn = engine.connect()
    try:
        for role in (runtime, maintenance):
            exists = conn.scalar(sa.text("SELECT 1 FROM pg_roles WHERE rolname=:r"), {"r": role})
            if not exists:
                conn.exec_driver_sql(f'CREATE ROLE "{role}" NOLOGIN NOSUPERUSER NOBYPASSRLS')
        schema = f"linked_{suffix}"
        conn.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
        conn.exec_driver_sql(f'SET search_path TO "{schema}"')
        conn.exec_driver_sql(
            "CREATE TABLE workspaces "
            "(id text, tenant_id text, state text, authority_epoch integer)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE workspace_memberships "
            "(id text, tenant_id text, workspace_id text, user_id text, state text, "
            "generation integer, authorization_version integer)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE memory_authority_decisions "
            "(id text, tenant_id text, user_id text, agent_id text, workspace_id text, "
            "membership_id text, membership_generation integer, "
            "workspace_authorization_version integer, workspace_epoch integer, "
            "actor_id text, decision text)"
        )
        for table in CANONICAL:
            workspace = (
                ", workspace_id text" if table in {"memory_semantic", "memory_procedural"} else ""
            )
            entity = ", subject_id text, object_id text" if table == "memory_semantic" else ""
            conn.exec_driver_sql(
                f"CREATE TABLE {table} (id text, tenant_id text, user_id text, "
                f"agent_id text{workspace}{entity}, authority_decision_id text)"
            )
        for table, columns in LINKED_DDL.items():
            conn.exec_driver_sql(f"CREATE TABLE {table} ({columns})")
        tables = (*CANONICAL, *LINKED_DDL, "memory_authority_decisions")
        for table in tables:
            conn.exec_driver_sql(f'GRANT ALL ON {table} TO "{runtime}"')
            conn.exec_driver_sql(f'GRANT ALL ON {table} TO "{maintenance}"')
        for table in ("workspaces", "workspace_memberships"):
            conn.exec_driver_sql(f'GRANT SELECT ON {table} TO "{runtime}"')
            conn.exec_driver_sql(f'GRANT SELECT ON {table} TO "{maintenance}"')
        conn.exec_driver_sql(f'GRANT USAGE ON SCHEMA "{schema}" TO "{runtime}"')
        conn.exec_driver_sql(f'GRANT USAGE ON SCHEMA "{schema}" TO "{maintenance}"')

        conn.exec_driver_sql(
            "INSERT INTO memory_episodic VALUES "
            "('own','t','u-a',NULL,'d-a'),('other','t','u-b',NULL,'d-b'),"
            "('shared-source','t','u-a',NULL,'d-w'),"
            "('shared-consumer','t','u-a',NULL,'d-w')"
        )
        conn.exec_driver_sql(
            "INSERT INTO memory_reflective VALUES "
            "('reflection-own','t','u-a',NULL,'d-a'),"
            "('reflection-other','t','u-b',NULL,'d-b'),"
            "('reflection-shared','t','u-a',NULL,'d-w')"
        )
        conn.exec_driver_sql(
            "INSERT INTO memory_semantic VALUES "
            "('semantic-own','t','u-a',NULL,NULL,'entity-own',NULL,'d-a'),"
            "('semantic-other','t','u-b',NULL,NULL,'entity-other',NULL,'d-b')"
        )
        conn.exec_driver_sql(
            "INSERT INTO memory_entities VALUES "
            "('entity-own','t','visible'),('entity-other','t','secret')"
        )
        conn.exec_driver_sql(
            "INSERT INTO memory_artifact VALUES "
            "('artifact-own','own','t'),('artifact-other','other','t')"
        )
        conn.exec_driver_sql(
            "INSERT INTO memory_embedding_identity VALUES "
            "('embedding-own','own','episodic','t'),"
            "('embedding-other','other','episodic','t')"
        )
        conn.exec_driver_sql(
            "INSERT INTO memory_lineage_edge VALUES "
            "('line-own','own','semantic-own','t'),"
            "('line-mixed','own','other','t')"
        )
        conn.exec_driver_sql(
            "INSERT INTO memory_reflection_link VALUES "
            "('reflect-own','own','reflection-own','t'),"
            "('reflect-mixed','own','reflection-other','t')"
        )
        conn.exec_driver_sql(
            "INSERT INTO memory_records VALUES ('legacy','u-a','private','private')"
        )
        conn.exec_driver_sql("INSERT INTO workspaces VALUES ('w','t','active',7)")
        conn.exec_driver_sql(
            "INSERT INTO workspace_memberships VALUES "
            "('m-a','t','w','u-a','active',2,3),"
            "('m-b','t','w','u-b','active',1,1)"
        )
        conn.exec_driver_sql(
            "INSERT INTO memory_authority_decisions VALUES "
            "('d-a','t','u-a',NULL,NULL,NULL,NULL,NULL,NULL,'u-a','allow'),"
            "('d-b','t','u-b',NULL,NULL,NULL,NULL,NULL,NULL,'u-b','allow'),"
            "('d-w','t','u-a',NULL,'w','m-a',2,3,7,'u-a','allow')"
        )
        conn.exec_driver_sql(
            "INSERT INTO memory_audit VALUES " "('audit-own','t','d-a'),('audit-other','t','d-b')"
        )

        # This fixture models 0096's already-live canonical boundary.  The
        # linked migration is tested only against rows the canonical boundary
        # exposes to the current authenticated principal.
        for table in CANONICAL:
            conn.exec_driver_sql(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
            conn.exec_driver_sql(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
            conn.exec_driver_sql(
                f"CREATE POLICY {table}_fixture ON {table} USING ("
                "tenant_id = current_setting('youtab.tenant_id', true) AND "
                "(user_id = NULLIF(current_setting('youtab.user_id', true), '') OR "
                "EXISTS (SELECT 1 FROM memory_authority_decisions d WHERE "
                f"d.id={table}.authority_decision_id AND "
                "d.workspace_id=NULLIF(current_setting('youtab.workspace_id',true),''))))"
            )
        conn.exec_driver_sql("ALTER TABLE memory_authority_decisions ENABLE ROW LEVEL SECURITY")
        conn.exec_driver_sql("ALTER TABLE memory_authority_decisions FORCE ROW LEVEL SECURITY")
        conn.exec_driver_sql(
            "CREATE POLICY memory_authority_decisions_principal_read "
            "ON memory_authority_decisions FOR SELECT TO youtab_app_runtime USING ("
            "tenant_id=current_setting('youtab.tenant_id',true) AND ("
            "user_id=NULLIF(current_setting('youtab.user_id',true),'') OR "
            "(workspace_id=NULLIF(current_setting('youtab.workspace_id',true),'') AND "
            "EXISTS (SELECT 1 FROM workspace_memberships wm JOIN workspaces w "
            "ON w.id=wm.workspace_id AND w.tenant_id=wm.tenant_id WHERE "
            "wm.tenant_id=memory_authority_decisions.tenant_id AND "
            "wm.workspace_id=memory_authority_decisions.workspace_id AND "
            "wm.user_id=NULLIF(current_setting('youtab.user_id',true),'') AND "
            "wm.state='active' AND w.state='active' AND "
            "w.authority_epoch=memory_authority_decisions.workspace_epoch))))"
        )
        conn.exec_driver_sql(
            "CREATE POLICY memory_authority_decisions_principal_insert "
            "ON memory_authority_decisions FOR INSERT TO youtab_app_runtime WITH CHECK ("
            "tenant_id=current_setting('youtab.tenant_id',true) AND decision='allow' AND "
            "actor_id=NULLIF(current_setting('youtab.user_id',true),'') AND "
            "user_id=NULLIF(current_setting('youtab.user_id',true),''))"
        )
        conn.exec_driver_sql(
            "CREATE POLICY memory_authority_decisions_maintenance_read "
            "ON memory_authority_decisions FOR SELECT TO youtab_memory_maintenance "
            "USING (current_user='youtab_memory_maintenance')"
        )

        # Existing rows predate 0097.  A separate committed transaction is
        # essential to prove that only genuinely new entity rows can use the
        # entity-before-semantic creation window.
        conn.commit()
        context = MigrationContext.configure(conn)
        with Operations.context(context):
            MIGRATION.upgrade()
        conn.commit()
        yield conn, runtime, schema
        conn.exec_driver_sql("RESET ROLE")
        conn.exec_driver_sql("RESET search_path")
        conn.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        conn.commit()
    finally:
        conn.close()
        engine.dispose()


def _as_user(conn, runtime: str, schema: str, user: str) -> None:
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')
    conn.exec_driver_sql(f'SET search_path TO "{schema}"')
    conn.execute(sa.text("SELECT set_config('youtab.tenant_id', 't', true)"))
    conn.execute(sa.text("SELECT set_config('youtab.user_id', :u, true)"), {"u": user})
    conn.execute(sa.text("SELECT set_config('youtab.agent_id', '', true)"))
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', '', true)"))


def test_same_tenant_user_cannot_read_linked_memory_of_another_principal(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-a")
    assert conn.scalars(sa.text("SELECT id FROM memory_entities ORDER BY id")).all() == [
        "entity-own"
    ]
    assert conn.scalars(sa.text("SELECT id FROM memory_artifact ORDER BY id")).all() == [
        "artifact-own"
    ]
    assert conn.scalars(sa.text("SELECT id FROM memory_embedding_identity ORDER BY id")).all() == [
        "embedding-own"
    ]
    assert conn.scalars(sa.text("SELECT id FROM memory_lineage_edge ORDER BY id")).all() == [
        "line-own"
    ]
    assert conn.scalars(sa.text("SELECT id FROM memory_reflection_link ORDER BY id")).all() == [
        "reflect-own"
    ]
    assert conn.scalars(sa.text("SELECT id FROM memory_audit ORDER BY id")).all() == ["audit-own"]


def test_authorized_link_creation_works_and_cross_user_parent_is_rejected(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-a")
    conn.execute(sa.text("INSERT INTO memory_artifact VALUES ('new-own','own','t')"))
    assert conn.scalar(sa.text("SELECT id FROM memory_artifact WHERE id='new-own'")) == "new-own"
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(sa.text("INSERT INTO memory_artifact VALUES ('forged','other','t')"))
    savepoint.rollback()


def test_entity_creation_remains_available_but_requires_visible_semantic_parent(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-a")
    created = conn.scalar(
        sa.text(
            "INSERT INTO memory_entities "
            "(id,tenant_id,name,owner_user_id) VALUES ('entity-new','t','new','u-a') "
            "RETURNING id"
        )
    )
    assert created == "entity-new"
    assert conn.scalar(sa.text("SELECT id FROM memory_entities WHERE id='entity-new'")) == (
        "entity-new"
    )
    conn.execute(
        sa.text(
            "INSERT INTO memory_semantic VALUES "
            "('semantic-new','t','u-a',NULL,NULL,'entity-new',NULL,'d-a')"
        )
    )
    assert (
        conn.scalar(sa.text("SELECT id FROM memory_entities WHERE id='entity-new'")) == "entity-new"
    )


def test_legacy_unscoped_memory_is_not_queryable_by_runtime(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-a")
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.ProgrammingError):
        conn.execute(sa.text("SELECT * FROM memory_records")).all()
    savepoint.rollback()


def test_cross_kind_canonical_id_collision_is_rejected_transactionally(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-a")
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.IntegrityError):
        conn.execute(sa.text("INSERT INTO memory_reflective VALUES ('own','t','u-a',NULL,'d-a')"))
    savepoint.rollback()


def test_same_value_canonical_update_does_not_duplicate_identity(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-a")
    assert (
        conn.execute(
            sa.text("UPDATE memory_episodic SET id=id, tenant_id=tenant_id WHERE id='own'")
        ).rowcount
        == 1
    )


def test_existing_canonical_rows_are_backfilled_despite_force_rls(pg):
    conn, _runtime, schema = pg
    conn.exec_driver_sql("RESET ROLE")
    assert conn.scalar(sa.text("SELECT count(*) FROM memory_canonical_identity")) == 9
    forced = conn.execute(
        sa.text(
            "SELECT relname, relforcerowsecurity FROM pg_class c "
            "JOIN pg_namespace n ON n.oid=c.relnamespace "
            "WHERE n.nspname=:schema AND relname = ANY(:tables) ORDER BY relname"
        ),
        {"schema": schema, "tables": list(CANONICAL)},
    ).all()
    assert len(forced) == len(CANONICAL)
    assert all(row.relforcerowsecurity for row in forced)


def test_existing_cross_kind_collision_aborts_backfill_and_restores_force_rls(pg):
    conn, _runtime, schema = pg
    conn.exec_driver_sql("RESET ROLE")
    savepoint = conn.begin_nested()
    for table in CANONICAL:
        conn.exec_driver_sql(f"DROP TRIGGER {table}_global_identity ON {table}")
    conn.exec_driver_sql("DROP FUNCTION youtab_sync_memory_canonical_identity()")
    conn.exec_driver_sql("DROP TABLE memory_canonical_identity")
    conn.exec_driver_sql("ALTER TABLE memory_reflective NO FORCE ROW LEVEL SECURITY")
    conn.exec_driver_sql("INSERT INTO memory_reflective VALUES ('own','t','u-a',NULL,'d-a')")
    conn.exec_driver_sql("ALTER TABLE memory_reflective FORCE ROW LEVEL SECURITY")

    context = MigrationContext.configure(conn)
    with Operations.context(context), pytest.raises(sa.exc.IntegrityError):
        MIGRATION._install_global_canonical_identity()
    savepoint.rollback()

    forced = conn.execute(
        sa.text(
            "SELECT bool_and(relforcerowsecurity) FROM pg_class c "
            "JOIN pg_namespace n ON n.oid=c.relnamespace "
            "WHERE n.nspname=:schema AND relname = ANY(:tables)"
        ),
        {"schema": schema, "tables": list(CANONICAL)},
    ).scalar_one()
    assert forced is True


def test_0096_authority_policies_are_not_broadened_and_maintenance_cannot_insert(pg):
    conn, runtime, schema = pg
    policies = conn.scalars(
        sa.text(
            "SELECT policyname FROM pg_policies WHERE schemaname=:schema "
            "AND tablename='memory_authority_decisions' ORDER BY policyname"
        ),
        {"schema": schema},
    ).all()
    assert policies == [
        "memory_authority_decisions_maintenance_read",
        "memory_authority_decisions_principal_insert",
        "memory_authority_decisions_principal_read",
    ]
    conn.exec_driver_sql('SET ROLE "youtab_memory_maintenance"')
    conn.exec_driver_sql(f'SET search_path TO "{schema}"')
    assert conn.scalar(
        sa.text("SELECT has_table_privilege(current_user,'memory_authority_decisions','SELECT')")
    )
    assert not conn.scalar(
        sa.text("SELECT has_table_privilege(current_user,'memory_authority_decisions','INSERT')")
    )
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.ProgrammingError):
        conn.execute(
            sa.text(
                "INSERT INTO memory_authority_decisions VALUES "
                "('forged-maint','t','u-a',NULL,NULL,NULL,NULL,NULL,NULL,'u-a','allow')"
            )
        )
    savepoint.rollback()
    conn.exec_driver_sql("RESET ROLE")


def test_runtime_outbox_acl_is_insert_only(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-a")
    assert conn.scalar(sa.text("SELECT has_table_privilege(current_user,'memory_outbox','INSERT')"))
    for privilege in ("SELECT", "UPDATE", "DELETE"):
        assert not conn.scalar(
            sa.text("SELECT has_table_privilege(current_user,'memory_outbox',:privilege)"),
            {"privilege": privilege},
        )
    conn.execute(sa.text("INSERT INTO memory_outbox VALUES ('out-own','t','d-a')"))
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(sa.text("INSERT INTO memory_outbox VALUES ('out-forged','t','d-b')"))
    savepoint.rollback()


def test_workspace_id_alone_cannot_authorize_entity_insert(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-c")
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', 'w', true)"))
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        conn.execute(
            sa.text(
                "INSERT INTO memory_entities "
                "(id,tenant_id,name,workspace_id) VALUES ('forged-w','t','forged','w')"
            )
        )
    savepoint.rollback()

    _as_user(conn, runtime, schema, "u-a")
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', 'w', true)"))
    assert (
        conn.scalar(
            sa.text(
                "INSERT INTO memory_entities "
                "(id,tenant_id,name,owner_user_id,workspace_id) "
                "VALUES ('allowed-w','t','allowed','u-a','w') "
                "RETURNING id"
            )
        )
        == "allowed-w"
    )


def test_shared_visibility_does_not_grant_borrowed_link_writes(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-b")
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', 'w', true)"))
    assert conn.scalars(
        sa.text("SELECT id FROM memory_episodic WHERE id LIKE 'shared-%' ORDER BY id")
    ).all() == ["shared-consumer", "shared-source"]

    borrowed_writes = (
        "INSERT INTO memory_artifact VALUES ('borrowed-artifact','shared-source','t')",
        "INSERT INTO memory_engineering VALUES ('borrowed-overlay','shared-source','t')",
        "INSERT INTO memory_lineage_edge VALUES "
        "('borrowed-line','shared-source','shared-consumer','t')",
        "INSERT INTO memory_reflection_link VALUES "
        "('borrowed-reflection','shared-source','reflection-shared','t')",
    )
    for statement in borrowed_writes:
        savepoint = conn.begin_nested()
        with pytest.raises(sa.exc.DBAPIError):
            conn.execute(sa.text(statement))
        savepoint.rollback()

    # Seed pre-existing linked rows as the owner, then prove a sharing member
    # cannot mutate, delete, or take over any visible parent-linked object.
    _as_user(conn, runtime, schema, "u-a")
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', 'w', true)"))
    conn.execute(
        sa.text("INSERT INTO memory_artifact VALUES ('shared-artifact','shared-source','t')")
    )
    _as_user(conn, runtime, schema, "u-b")
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', 'w', true)"))
    assert (
        conn.scalar(sa.text("SELECT count(*) FROM memory_artifact WHERE id='shared-artifact'")) == 1
    )
    assert (
        conn.execute(
            sa.text(
                "UPDATE memory_artifact SET memory_id='shared-consumer' WHERE id='shared-artifact'"
            )
        ).rowcount
        == 0
    )
    assert (
        conn.execute(
            sa.text("UPDATE memory_artifact SET id='taken-over' WHERE id='shared-artifact'")
        ).rowcount
        == 0
    )
    assert (
        conn.execute(sa.text("DELETE FROM memory_artifact WHERE id='shared-artifact'")).rowcount
        == 0
    )

    _as_user(conn, runtime, schema, "u-a")
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', 'w', true)"))
    own_writes = (
        "INSERT INTO memory_artifact VALUES ('own-shared-artifact','shared-source','t')",
        "INSERT INTO memory_engineering VALUES ('own-shared-overlay','shared-source','t')",
        "INSERT INTO memory_lineage_edge VALUES "
        "('own-shared-line','shared-source','shared-consumer','t')",
        "INSERT INTO memory_reflection_link VALUES "
        "('own-shared-reflection','shared-source','reflection-shared','t')",
    )
    for statement in own_writes:
        conn.execute(sa.text(statement))
    assert (
        conn.execute(
            sa.text(
                "UPDATE memory_artifact SET memory_id='shared-consumer' WHERE id='shared-artifact'"
            )
        ).rowcount
        == 1
    )
    assert (
        conn.execute(sa.text("DELETE FROM memory_artifact WHERE id='shared-artifact'")).rowcount
        == 1
    )


def test_shared_entity_and_workspace_read_cannot_authorize_mutation(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-a")
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', 'w', true)"))
    conn.execute(
        sa.text(
            "INSERT INTO memory_entities "
            "(id,tenant_id,name,owner_user_id,workspace_id) "
            "VALUES ('entity-shared','t','author-owned','u-a','w')"
        )
    )

    _as_user(conn, runtime, schema, "u-b")
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', 'w', true)"))
    assert (
        conn.scalar(sa.text("SELECT name FROM memory_entities WHERE id='entity-shared'"))
        == "author-owned"
    )
    for statement in (
        "UPDATE memory_entities SET name='borrowed' WHERE id='entity-shared'",
        "UPDATE memory_entities SET owner_user_id='u-b' WHERE id='entity-shared'",
        "DELETE FROM memory_entities WHERE id='entity-shared'",
    ):
        assert conn.execute(sa.text(statement)).rowcount == 0

    _as_user(conn, runtime, schema, "u-a")
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', 'w', true)"))
    assert (
        conn.execute(
            sa.text("UPDATE memory_entities SET name='author-update' WHERE id='entity-shared'")
        ).rowcount
        == 1
    )
    assert (
        conn.execute(sa.text("DELETE FROM memory_entities WHERE id='entity-shared'")).rowcount == 1
    )


def test_rls_tables_have_no_all_command_policy(pg):
    conn, _runtime, schema = pg
    rows = conn.scalars(
        sa.text(
            "SELECT tablename FROM pg_policies WHERE schemaname=:schema "
            "AND tablename = ANY(:tables) AND cmd='ALL'"
        ),
        {"schema": schema, "tables": list(MIGRATION._RLS_TABLES)},
    ).all()
    assert rows == []


def test_projection_is_not_writable_from_request_runtime(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-a")
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.ProgrammingError):
        conn.execute(
            sa.text(
                "INSERT INTO memory_graph_projection VALUES " "('graph-own','t','u-a',NULL,'d-a')"
            )
        )
    savepoint.rollback()


def test_worker_tables_are_runtime_denied_and_maintenance_available(pg):
    conn, runtime, schema = pg
    _as_user(conn, runtime, schema, "u-a")
    for table in (
        "memory_compaction_audit",
        "memory_embedding_reindex_cursor",
        "memory_legacy_backfill_state",
        "memory_legacy_ownership_quarantine",
    ):
        assert not conn.scalar(
            sa.text("SELECT has_table_privilege(current_user,:table,'SELECT')"),
            {"table": table},
        )
    conn.exec_driver_sql("RESET ROLE")
    conn.exec_driver_sql('SET ROLE "youtab_memory_maintenance"')
    conn.exec_driver_sql(f'SET search_path TO "{schema}"')
    for table in (
        "memory_compaction_audit",
        "memory_embedding_reindex_cursor",
        "memory_legacy_backfill_state",
        "memory_legacy_ownership_quarantine",
    ):
        assert conn.scalar(
            sa.text("SELECT has_table_privilege(current_user,:table,'SELECT')"),
            {"table": table},
        )
    conn.exec_driver_sql("RESET ROLE")


def test_downgrade_refuses_while_linked_or_canonical_memory_exists(pg):
    conn, _runtime, _schema = pg
    conn.exec_driver_sql("RESET ROLE")
    savepoint = conn.begin_nested()
    context = MigrationContext.configure(conn)
    with Operations.context(context), pytest.raises(RuntimeError, match="protected linked Memory"):
        MIGRATION.downgrade()
    savepoint.rollback()


def test_empty_schema_can_downgrade_and_reupgrade_without_drift(pg):
    conn, _runtime, _schema = pg
    conn.exec_driver_sql("RESET ROLE")
    savepoint = conn.begin_nested()
    for table in MIGRATION._RLS_TABLES:
        conn.exec_driver_sql(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        conn.exec_driver_sql(f"DELETE FROM {table}")
    for table in MIGRATION._MAINTENANCE_ONLY_TABLES:
        conn.exec_driver_sql(f"DELETE FROM {table}")
    for table in MIGRATION._CANONICAL_KINDS.values():
        conn.exec_driver_sql(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        conn.exec_driver_sql(f"DELETE FROM {table}")

    context = MigrationContext.configure(conn)
    with Operations.context(context):
        MIGRATION.downgrade()
    assert not sa.inspect(conn).has_table("memory_canonical_identity")
    assert "owner_user_id" not in {
        column["name"] for column in sa.inspect(conn).get_columns("memory_entities")
    }

    with Operations.context(context):
        MIGRATION.upgrade()
    assert sa.inspect(conn).has_table("memory_canonical_identity")
    assert "owner_user_id" in {
        column["name"] for column in sa.inspect(conn).get_columns("memory_entities")
    }
    savepoint.rollback()
