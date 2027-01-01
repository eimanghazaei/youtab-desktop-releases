"""Actual PostgreSQL CHECK migration/rollback on owned temporary state only."""

import importlib.util
import os
from pathlib import Path

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError


def test_profile_flag_migration_and_explicit_rollback():
    url = os.environ["DATABASE_URL"]
    assert url.startswith("postgresql"), "Real owned PostgreSQL required, never a skipped PASS"
    path = Path("/audit/alembic/versions/0120_simorgh_inference_profile.py")
    spec = importlib.util.spec_from_file_location("owned_flag_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = create_engine(url)
    try:
        with engine.connect() as connection:
            old = ",".join(f"'{name}'" for name in migration._OLD)
            connection.exec_driver_sql(
                "CREATE TEMP TABLE cognitive_layer_flags (tenant_id varchar(64), flag_name varchar(64), enabled boolean, CONSTRAINT ck_cognitive_layer_flags_known_flag CHECK (flag_name IN ("
                + old
                + ")))"
            )
            connection.commit()
            with pytest.raises(IntegrityError), connection.begin():
                connection.exec_driver_sql(
                    "INSERT INTO cognitive_layer_flags VALUES ('owned','simorgh_inference_enabled',false)"
                )
            with connection.begin(), Operations.context(MigrationContext.configure(connection)):
                migration.upgrade()
            assert (
                connection.exec_driver_sql(
                    "SELECT COUNT(*) FROM cognitive_layer_flags"
                ).scalar_one()
                == 0
            )
            connection.commit()
            with connection.begin():
                connection.exec_driver_sql(
                    "INSERT INTO cognitive_layer_flags VALUES ('owned','simorgh_inference_enabled',false)"
                )
            with (
                pytest.raises(RuntimeError, match="explicitly"),
                connection.begin(),
                Operations.context(MigrationContext.configure(connection)),
            ):
                migration.downgrade()
            with connection.begin():
                connection.exec_driver_sql(
                    "DELETE FROM cognitive_layer_flags WHERE flag_name='simorgh_inference_enabled'"
                )
            with connection.begin(), Operations.context(MigrationContext.configure(connection)):
                migration.downgrade()
            with pytest.raises(IntegrityError), connection.begin():
                connection.exec_driver_sql(
                    "INSERT INTO cognitive_layer_flags VALUES ('owned','simorgh_inference_enabled',false)"
                )
    finally:
        engine.dispose()
