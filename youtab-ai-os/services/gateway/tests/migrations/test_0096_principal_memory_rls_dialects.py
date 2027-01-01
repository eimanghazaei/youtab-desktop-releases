"""Dialect boundary for PostgreSQL-only principal Memory RLS DDL."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "0096_principal_aware_memory_rls.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "_migration_0096_principal_memory_rls_dialects", _MIGRATION_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
MIGRATION = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MIGRATION)


def test_sqlite_upgrade_and_downgrade_are_explicit_noops() -> None:
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        context = MigrationContext.configure(connection)
        operations = Operations(context)
        original_op = MIGRATION.op
        MIGRATION.op = operations
        try:
            MIGRATION.upgrade()
            MIGRATION.downgrade()
        finally:
            MIGRATION.op = original_op
