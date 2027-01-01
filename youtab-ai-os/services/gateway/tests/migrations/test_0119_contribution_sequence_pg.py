"""Real PostgreSQL proof for the 0119 contribution_sequence backfill.

The migration sandbox round-trips 0119 on an EMPTY schema AS A SUPERUSER, which
can never exercise the real failure: ``learning_contribution_lineage`` carries
``FORCE ROW LEVEL SECURITY`` (0110) whose policies grant visibility only to a
tenant-scoped learning principal, and production migrations run as the
NOBYPASSRLS owner ``youtab_migrator`` with no such request context. Under FORCE
RLS the backfill therefore saw zero rows, left every ``contribution_sequence``
NULL, and aborted at ``SET NOT NULL`` — while a superuser sandbox (RLS bypassed)
stayed green.

This proof reproduces that exact condition: it seeds rows as the superuser
(bypassing RLS), then runs the 0119 upgrade **as youtab_migrator** (subject to
FORCE RLS). Before the fix this aborts with NotNullViolation; after it (the
migration drops FORCE for the backfill and restores it) every row receives a
non-null, correctly ordered sequence. Opt-in and JUnit-gated so a skip cannot
pass for green.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext

_REQUIRED = os.environ.get("YOUTAB_REQUIRE_CONTRIBUTION_SEQUENCE_MIGRATION_PG") == "1"
pytestmark = pytest.mark.skipif(
    not _REQUIRED,
    reason=(
        "0119 backfill proof seeds a populated database and runs the migration "
        "as the NOBYPASSRLS migration role; the blocking CI invocation opts in"
    ),
)

_GATEWAY = Path(__file__).resolve().parents[2]
_REVISION_0118 = "0118_memory_claim_maintenance_grants"
_REVISION_0119 = "0119_contribution_sequence"
_HEX = "a" * 64  # satisfies the ck_learning_contribution_digests 64-hex CHECK


def _superuser_url() -> str:
    # Bypasses RLS: used only to seed rows and to read them back for assertions.
    url = os.environ.get("CONTRIBUTION_SEQUENCE_MIGRATION_TEST_DATABASE_URL", "")
    if not url:
        pytest.fail("CONTRIBUTION_SEQUENCE_MIGRATION_TEST_DATABASE_URL is required")
    if not url.startswith(("postgresql://", "postgresql+psycopg://")):
        pytest.fail("0119 backfill proof requires a real PostgreSQL URL")
    return url


def _migrator_url() -> str:
    # The NOBYPASSRLS migration role that owns the tables: running the migration
    # through it is what actually reproduces the FORCE-RLS failure.
    url = os.environ.get("CONTRIBUTION_SEQUENCE_MIGRATION_MIGRATOR_URL", "")
    if not url:
        pytest.fail(
            "CONTRIBUTION_SEQUENCE_MIGRATION_MIGRATOR_URL (youtab_migrator) is required; "
            "running the migration as a superuser would silently bypass RLS"
        )
    if not url.startswith(("postgresql://", "postgresql+psycopg://")):
        pytest.fail("0119 backfill proof requires a real PostgreSQL URL")
    return url


def _alembic_config(url: str) -> Config:
    config = Config(str(_GATEWAY / "alembic.ini"))
    config.set_main_option("script_location", str(_GATEWAY / "alembic"))
    # A concrete URL (no "${") so alembic/env.py keeps it instead of overriding
    # from DATABASE_URL — this is how the migration runs as youtab_migrator.
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


def _current_revision(engine: sa.Engine) -> str | None:
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


def _seed_candidate(connection: sa.Connection, *, tenant: str, candidate: str, count: int) -> None:
    connection.execute(
        sa.text(
            "INSERT INTO learning_candidates ("
            "candidate_id, tenant_id, product_id, owner_type, learning_plane, candidate_kind, "
            "artifact_ref, artifact_digest, provenance_digest, producer_principal_id, metadata_json"
            ") VALUES ("
            ":candidate, :tenant, 'seqproof-product', 'system', 'knowledge', 'note', "
            ":artifact_ref, :digest, :digest, 'seqproof-producer', CAST('{}' AS json))"
        ),
        {
            "candidate": candidate,
            "tenant": tenant,
            "artifact_ref": f"artifact://{candidate}",
            "digest": _HEX,
        },
    )
    for index in range(count):
        connection.execute(
            sa.text(
                "INSERT INTO learning_contribution_lineage ("
                "contribution_id, tenant_id, candidate_id, source_kind, source_ref, "
                "source_digest, epistemic_class, rights_basis, contribution_digest, created_at"
                ") VALUES ("
                ":cid, :tenant, :candidate, 'observation', :source_ref, :digest, "
                "'observed', 'legitimate_interest', :digest, :created_at)"
            ),
            {
                "cid": f"{candidate}-contribution-{index}",
                "tenant": tenant,
                "candidate": candidate,
                "source_ref": f"source://{candidate}/{index}",
                "digest": _HEX,
                "created_at": datetime(2026, 1, 1, 0, 0, index, tzinfo=UTC),
            },
        )


def test_0119_backfills_every_row_under_force_rls() -> None:
    superuser_engine = sa.create_engine(_superuser_url())
    migrator_config = _alembic_config(_migrator_url())
    try:
        # The CI step cloned the schema-bearing youtab_ai database and downgraded
        # it to 0118 (the chain is not runnable from an empty base).
        assert _current_revision(superuser_engine) == _REVISION_0118, (
            "0119 proof expects the database at 0118; the CI step must clone "
            "youtab_ai and downgrade to 0118 before invoking this test"
        )

        tenant = "seqproof-tenant"
        # Seed as the superuser so the RLS INSERT policy does not block the setup.
        with superuser_engine.begin() as connection:
            _seed_candidate(connection, tenant=tenant, candidate="cand-a", count=5)
            _seed_candidate(connection, tenant=tenant, candidate="cand-b", count=3)

        # Run the migration as youtab_migrator (NOBYPASSRLS) under FORCE RLS.
        # Before the fix this aborts with NotNullViolation because the backfill
        # sees no rows; after it the migration drops FORCE for the backfill.
        command.upgrade(migrator_config, _REVISION_0119)

        inspector = sa.inspect(superuser_engine)
        columns = {c["name"]: c for c in inspector.get_columns("learning_contribution_lineage")}
        assert "contribution_sequence" in columns
        assert columns["contribution_sequence"]["nullable"] is False

        with superuser_engine.connect() as connection:
            null_count = connection.execute(
                sa.text(
                    "SELECT count(*) FROM learning_contribution_lineage "
                    "WHERE contribution_sequence IS NULL"
                )
            ).scalar_one()
            assert null_count == 0
            sequence_a = connection.execute(
                sa.text(
                    "SELECT array_agg(contribution_sequence ORDER BY created_at) "
                    "FROM learning_contribution_lineage WHERE candidate_id = 'cand-a'"
                )
            ).scalar_one()
            assert sequence_a == [0, 1, 2, 3, 4]
            sequence_b = connection.execute(
                sa.text(
                    "SELECT array_agg(contribution_sequence ORDER BY created_at) "
                    "FROM learning_contribution_lineage WHERE candidate_id = 'cand-b'"
                )
            ).scalar_one()
            assert sequence_b == [0, 1, 2]
            # FORCE RLS must be restored (relforcerowsecurity = true) so the fix
            # does not silently leave the table's tenant isolation weakened.
            forced = connection.execute(
                sa.text(
                    "SELECT relforcerowsecurity FROM pg_class "
                    "WHERE oid = 'learning_contribution_lineage'::regclass"
                )
            ).scalar_one()
            assert forced is True
    finally:
        superuser_engine.dispose()
