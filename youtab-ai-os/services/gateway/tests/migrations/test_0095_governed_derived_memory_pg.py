"""Execute the real 0095 Alembic upgrade/downgrade boundary on PostgreSQL."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext

pytestmark = pytest.mark.skipif(
    os.getenv("YOUTAB_REQUIRE_0095_MIGRATION_PG") != "1",
    reason="0095 proof moves a dedicated real PostgreSQL database",
)
_GATEWAY = Path(__file__).resolve().parents[2]


def _world():
    url = os.environ.get("WP12_MIGRATION_TEST_DATABASE_URL", "")
    if not url.startswith(("postgresql://", "postgresql+psycopg://", "postgresql+psycopg2://")):
        pytest.fail("WP12_MIGRATION_TEST_DATABASE_URL must be a dedicated PostgreSQL database")
    config = Config(str(_GATEWAY / "alembic.ini"))
    config.set_main_option("script_location", str(_GATEWAY / "alembic"))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return sa.create_engine(url), config


def _revision(engine):
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


def test_0095_real_alembic_round_trip_and_loss_guard():
    engine, config = _world()
    command.downgrade(config, "0094_reflection_grant_consumption")
    assert _revision(engine) == "0094_reflection_grant_consumption"
    command.upgrade(config, "0095_governed_derived_memory")
    assert _revision(engine) == "0095_governed_derived_memory"
    with engine.begin() as connection:
        columns = sa.inspect(connection).get_columns("memory_graph_projection")
        assert {column["name"] for column in columns} >= {
            "tenant_id",
            "user_id",
            "workspace_id",
            "authority_decision_id",
            "memory_kind",
            "memory_id",
            "provenance_source_ids",
        }
    command.downgrade(config, "0094_reflection_grant_consumption")
    command.upgrade(config, "0095_governed_derived_memory")
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "INSERT INTO memory_legacy_ownership_quarantine "
                "(memory_kind,memory_id,tenant_id,reason,source_ids) "
                "VALUES ('semantic','guard-proof','tenant','proof','[]')"
            )
        )
    with pytest.raises(RuntimeError, match="truth would be lost"):
        command.downgrade(config, "0094_reflection_grant_consumption")
    assert _revision(engine) == "0095_governed_derived_memory"
