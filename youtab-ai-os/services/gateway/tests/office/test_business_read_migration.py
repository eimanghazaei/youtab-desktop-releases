"""Migration smoke: existing workspaces remain default-denied across upgrade."""

import importlib.util
import os
from pathlib import Path

from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import CheckConstraint, Column, MetaData, String, Table, create_engine, inspect


def test_business_read_upgrade_and_downgrade_keep_existing_rows_denied(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "alembic/versions/0121_business_read_policy.py"
    spec = importlib.util.spec_from_file_location("business_read_migration", path)
    assert spec and spec.loader
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = create_engine(os.getenv("BUSINESS_READ_MIGRATION_DATABASE_URL", "sqlite:///:memory:"))
    with engine.begin() as connection:
        metadata = MetaData()
        Table("workspaces", metadata, Column("id", String, primary_key=True))
        Table(
            "cognitive_layer_flags", metadata,
            Column("tenant_id", String, primary_key=True),
            Column("flag_name", String, primary_key=True),
            CheckConstraint(
                "flag_name IN (" + ", ".join(f"'{name}'" for name in migration._OLD) + ")",
                name="ck_cognitive_layer_flags_known_flag",
            ),
        )
        metadata.create_all(connection)
        connection.exec_driver_sql("INSERT INTO workspaces (id) VALUES ('existing')")
        monkeypatch.setattr(migration, "op", Operations(MigrationContext.configure(connection)))
        migration.upgrade()
        row = connection.exec_driver_sql(
            "SELECT business_read_enabled, business_read_policy_version "
            "FROM workspaces WHERE id='existing'"
        ).one()
        assert row == (0, None)
        connection.exec_driver_sql(
            "INSERT INTO cognitive_layer_flags (tenant_id, flag_name) "
            "VALUES ('tenant-a', 'simorgh_business_read_enabled')"
        )
        connection.exec_driver_sql(
            "DELETE FROM cognitive_layer_flags WHERE flag_name='simorgh_business_read_enabled'"
        )
        migration.downgrade()
        assert "business_read_enabled" not in {
            column["name"] for column in inspect(connection).get_columns("workspaces")
        }
