"""Real-PostgreSQL proof for ADR-0068 claim isolation and migration safety.

Runs migration 0117 as a non-bypass migrator role, then, as a non-bypass runtime
role, proves principal-scoped RLS denies cross-tenant and same-tenant-cross-user
reads/writes, that the partial unique index enforces one current version per
identity, and that the downgrade refuses to drop populated claim tables.

Fails closed: skips (or, with YOUTAB_REQUIRE_MEMORY_CLAIMS_PG=1, fails) when no
disposable PostgreSQL is configured, so an un-run proof is never reported PASS.
"""

from __future__ import annotations

import importlib.util
import os
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

_REQUIRED = os.environ.get("YOUTAB_REQUIRE_MEMORY_CLAIMS_PG") == "1"
_URL = os.environ.get("MEMORY_CLAIMS_TEST_DATABASE_URL") or os.environ.get("TEST_DATABASE_URL", "")

if not _URL.startswith("postgresql"):
    if _REQUIRED:  # pragma: no cover - CI required-mode guard
        raise RuntimeError(
            "YOUTAB_REQUIRE_MEMORY_CLAIMS_PG=1 but no PostgreSQL DSN "
            "(MEMORY_CLAIMS_TEST_DATABASE_URL / TEST_DATABASE_URL)"
        )
    pytestmark = pytest.mark.skip(reason="no disposable PostgreSQL configured")

_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0117_memory_claims.py"
)
_SPEC = importlib.util.spec_from_file_location("_migration_0117_memory_claims", _MIGRATION_PATH)
assert _SPEC is not None and _SPEC.loader is not None
MIGRATION = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MIGRATION)

_GRANT_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "0118_memory_claim_maintenance_grants.py"
)
_GRANT_SPEC = importlib.util.spec_from_file_location(
    "_migration_0118_memory_claim_maintenance_grants", _GRANT_MIGRATION_PATH
)
assert _GRANT_SPEC is not None and _GRANT_SPEC.loader is not None
GRANT_MIGRATION = importlib.util.module_from_spec(_GRANT_SPEC)
_GRANT_SPEC.loader.exec_module(GRANT_MIGRATION)

TABLES_REVERSED = [
    "memory_claim_projection_state",
    "memory_claim_erasure_events",
    "memory_claim_embedding_jobs",
    "memory_claim_projection_outbox",
    "memory_claim_derivations",
    "memory_claim_lifecycle_events",
    "memory_claim_supersession_events",
    "memory_claim_authority_decisions",
    "memory_claim_assertions",
    "memory_semantic_facts",
    "memory_claim_extraction_jobs",
]


def test_revision_chain():
    assert MIGRATION.revision == "0117_memory_claims"
    assert MIGRATION.down_revision == "0116_verify_loop_step"
    assert GRANT_MIGRATION.revision == "0118_memory_claim_maintenance_grants"
    assert GRANT_MIGRATION.down_revision == MIGRATION.revision


@pytest.fixture()
def db():
    engine = sa.create_engine(_URL)
    suffix = uuid.uuid4().hex[:10]
    runtime = f"claims_rt_{suffix}"
    migrator = f"claims_mg_{suffix}"
    maintenance = "youtab_memory_maintenance"
    with engine.begin() as conn:
        conn.exec_driver_sql(f'CREATE ROLE "{runtime}" NOLOGIN NOSUPERUSER NOBYPASSRLS')
        conn.exec_driver_sql(
            f'CREATE ROLE "{migrator}" NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE '
            "NOREPLICATION NOBYPASSRLS"
        )
        conn.exec_driver_sql(f'GRANT "{migrator}" TO CURRENT_USER')
        conn.exec_driver_sql(f'GRANT "{runtime}" TO CURRENT_USER')
        if not conn.scalar(sa.text("SELECT 1 FROM pg_roles WHERE rolname=:n"), {"n": maintenance}):
            conn.exec_driver_sql(f'CREATE ROLE "{maintenance}" NOLOGIN NOSUPERUSER NOBYPASSRLS')
        conn.exec_driver_sql(f'GRANT USAGE, CREATE ON SCHEMA public TO "{migrator}"')
        conn.exec_driver_sql(f'GRANT USAGE ON SCHEMA public TO "{runtime}", "{maintenance}"')

        context = MigrationContext.configure(conn)
        previous = MIGRATION.op
        previous_grants = GRANT_MIGRATION.op
        MIGRATION.op = Operations(context)
        GRANT_MIGRATION.op = Operations(context)
        try:
            yield conn, runtime, migrator, maintenance
        finally:
            MIGRATION.op = previous
            GRANT_MIGRATION.op = previous_grants
            conn.exec_driver_sql("RESET ROLE")
            for table in TABLES_REVERSED:
                conn.exec_driver_sql(f"DROP TABLE IF EXISTS {table} CASCADE")
            # DROP OWNED clears every privilege/object still attached to the test
            # roles (schema grants, table grants) so DROP ROLE has no dependency.
            conn.exec_driver_sql(f'DROP OWNED BY "{runtime}", "{migrator}"')
            conn.exec_driver_sql(f'DROP ROLE IF EXISTS "{runtime}"')
            conn.exec_driver_sql(f'DROP ROLE IF EXISTS "{migrator}"')
    engine.dispose()


def _upgrade(conn, migrator):
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')
    assert conn.scalar(sa.text("SELECT current_user")) == migrator
    assert conn.execute(
        sa.text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname=current_user")
    ).one() == (False, False)
    MIGRATION.upgrade()
    conn.exec_driver_sql("RESET ROLE")
    # Broad table grants; RLS (not the grant) is what scopes rows.
    for table in reversed(TABLES_REVERSED):
        conn.exec_driver_sql(f'GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO "{migrator}"')


def _upgrade_maintenance_grants(conn, migrator):
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')
    GRANT_MIGRATION.upgrade()
    conn.exec_driver_sql("RESET ROLE")


def _direct_table_grants(conn, role, tables):
    return set(
        conn.execute(
            sa.text(
                "SELECT table_name, privilege_type FROM information_schema.role_table_grants "
                "WHERE table_schema = 'public' AND grantee = :role "
                "AND table_name = ANY(:tables)"
            ),
            {"role": role, "tables": list(tables)},
        )
    )


def _principal(conn, *, tenant, user=""):
    conn.execute(sa.text("SELECT set_config('youtab.tenant_id', :v, true)"), {"v": tenant})
    conn.execute(sa.text("SELECT set_config('youtab.user_id', :v, true)"), {"v": user})
    conn.execute(sa.text("SELECT set_config('youtab.workspace_id', '', true)"))
    conn.execute(sa.text("SELECT set_config('youtab.agent_id', '', true)"))


def _insert_job(conn, *, job_id, tenant, user, key):
    conn.exec_driver_sql(
        "INSERT INTO memory_claim_extraction_jobs "
        "(job_id, tenant_id, user_id, memory_domain, source_memory_id, source_kind, "
        "source_generation, source_content_hash, purpose, eligibility_policy_generation, "
        "schema_generation, idempotency_key, state, attempts, max_attempts, error_class) "
        f"VALUES ('{job_id}','{tenant}','{user}','simorgh','m1','episodic',1,'h','p',1,1,"
        f"'{key}','queued',0,5,'none')"
    )


def test_rls_denies_cross_tenant_and_cross_user(db):
    conn, runtime, migrator, _maint = db
    _upgrade(conn, migrator)
    # Owner grants the runtime role its (broad) privileges as themselves.
    for table in reversed(TABLES_REVERSED):
        conn.exec_driver_sql(f'GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO "{runtime}"')
    conn.exec_driver_sql(f'SET ROLE "{runtime}"')

    _principal(conn, tenant="t-a", user="u-a")
    _insert_job(conn, job_id="j-a", tenant="t-a", user="u-a", key="k-a")
    assert conn.scalars(sa.text("SELECT job_id FROM memory_claim_extraction_jobs")).all() == ["j-a"]

    # Cross-tenant: another tenant sees nothing and cannot forge a t-a row.
    _principal(conn, tenant="t-b", user="u-a")
    assert conn.scalars(sa.text("SELECT job_id FROM memory_claim_extraction_jobs")).all() == []
    sp = conn.begin_nested()
    with pytest.raises(sa.exc.DBAPIError):
        _insert_job(conn, job_id="forged", tenant="t-a", user="u-a", key="k-forge")
    sp.rollback()

    # Same tenant, different user: the user-scoped row is invisible.
    _principal(conn, tenant="t-a", user="u-b")
    assert conn.scalars(sa.text("SELECT job_id FROM memory_claim_extraction_jobs")).all() == []

    # Back to the owner principal: visible again.
    _principal(conn, tenant="t-a", user="u-a")
    assert conn.scalars(sa.text("SELECT job_id FROM memory_claim_extraction_jobs")).all() == ["j-a"]


def test_partial_unique_enforces_one_current_version(db):
    conn, runtime, migrator, _maint = db
    _upgrade(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')
    _principal(conn, tenant="t-a", user="u-a")
    _insert_job(conn, job_id="j1", tenant="t-a", user="u-a", key="k1")

    def insert_assertion(aid):
        conn.exec_driver_sql(
            "INSERT INTO memory_claim_assertions "
            "(assertion_id, tenant_id, user_id, memory_domain, job_id, source_memory_id, "
            "source_generation, source_content_hash, fingerprint, slot_fingerprint, subject, "
            "predicate, object_type, object_value, polarity, qualifiers, trust_source, "
            "effective_state) VALUES "
            f"('{aid}','t-a','u-a','simorgh','j1','m1',1,'h','fp1','slot1','user','uses',"
            "'string','\"x\"','positive','{}','ai_inferred','active')"
        )

    insert_assertion("a1")
    sp = conn.begin_nested()
    with pytest.raises(sa.exc.IntegrityError):
        insert_assertion("a2")  # same (tenant, source, generation, fingerprint), current
    sp.rollback()


def test_downgrade_refuses_when_populated(db):
    conn, runtime, migrator, _maint = db
    _upgrade(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')
    _principal(conn, tenant="t-a", user="u-a")
    _insert_job(conn, job_id="j1", tenant="t-a", user="u-a", key="k1")
    with pytest.raises(RuntimeError, match="downgrade refused"):
        MIGRATION.downgrade()
    conn.exec_driver_sql("RESET ROLE")


def test_downgrade_drops_when_empty(db):
    conn, runtime, migrator, _maint = db
    _upgrade(conn, migrator)
    conn.exec_driver_sql(f'SET ROLE "{migrator}"')
    MIGRATION.downgrade()
    conn.exec_driver_sql("RESET ROLE")
    remaining = conn.scalar(
        sa.text(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_name LIKE 'memory_claim%' OR table_name = 'memory_semantic_facts'"
        )
    )
    assert remaining == 0


def test_maintenance_grants_are_applied_after_claim_tables_exist(db):
    conn, _runtime, migrator, maintenance = db
    _upgrade(conn, migrator)
    _upgrade_maintenance_grants(conn, migrator)

    expected = {
        (table, privilege)
        for table, privileges in GRANT_MIGRATION._TABLE_PRIVILEGES.items()
        for privilege in privileges
    }
    assert _direct_table_grants(conn, maintenance, GRANT_MIGRATION._TABLE_PRIVILEGES) == expected
    assert (
        conn.scalar(
            sa.text("SELECT has_sequence_privilege(:role, :sequence, 'SELECT,USAGE')"),
            {"role": maintenance, "sequence": "public.memory_claim_projection_outbox_id_seq"},
        )
        is True
    )
