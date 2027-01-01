"""The customer-key schema migrates and refuses a lossy downgrade."""

import importlib.util
import os
from pathlib import Path

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine


def test_customer_key_migration_on_owned_postgres() -> None:
    url = os.environ["SIMORGH_OWNED_PG_URL"]
    assert url.startswith("postgresql") and "@127.0.0.1:" in url
    path = Path("/src/services/gateway/alembic/versions/0126_simorgh_customer_keys.py")
    spec = importlib.util.spec_from_file_location("customer_key_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = create_engine(url)
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("CREATE TEMP TABLE api_keys (id text PRIMARY KEY)")
            connection.exec_driver_sql("INSERT INTO api_keys (id) VALUES ('legacy-key')")
            connection.commit()
            with connection.begin(), Operations.context(MigrationContext.configure(connection)):
                migration.upgrade()
            row = connection.exec_driver_sql(
                "SELECT key_kind, workspace_id, expires_at FROM api_keys WHERE id='legacy-key'"
            ).one()
            assert row == ("legacy", None, None)
            connection.commit()
            with connection.begin():
                connection.exec_driver_sql(
                    "INSERT INTO api_keys (id,key_kind,workspace_id) "
                    "VALUES ('customer-key','simorgh_customer','workspace-a')"
                )
            with pytest.raises(RuntimeError, match="Revoke and remove"), connection.begin(), Operations.context(
                MigrationContext.configure(connection)
            ):
                migration.downgrade()
            with connection.begin():
                connection.exec_driver_sql("DELETE FROM api_keys WHERE id='customer-key'")
            with connection.begin(), Operations.context(MigrationContext.configure(connection)):
                migration.downgrade()
            assert connection.exec_driver_sql(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name='api_keys' AND column_name='key_kind'"
            ).first() is None
    finally:
        engine.dispose()
