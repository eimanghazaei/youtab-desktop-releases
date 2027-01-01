"""0105-0108 round-trip and lifecycle enforcement on real PostgreSQL."""

from __future__ import annotations

import importlib.util
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

PG_URL = os.getenv("SESSION_LIFECYCLE_PG_URL", "")
pytestmark = pytest.mark.skipif(
    not PG_URL.startswith(("postgresql://", "postgresql+psycopg2://")),
    reason="SESSION_LIFECYCLE_PG_URL must name real PostgreSQL",
)
VERSIONS = Path(__file__).parents[2] / "alembic" / "versions"


def _migration(name: str):
    path = VERSIONS / name
    spec = importlib.util.spec_from_file_location(f"test_{path.stem}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MIGRATIONS = (
    _migration("0105_agent_projects.py"),
    _migration("0106_agent_sessions.py"),
    _migration("0107_agent_run_session_id.py"),
    _migration("0108_agent_session_runs.py"),
)


def _apply(connection, module, operation: str) -> None:
    original = getattr(module, "op", None)
    module.op = Operations(MigrationContext.configure(connection))
    try:
        getattr(module, operation)()
    finally:
        if original is None:
            del module.op
        else:
            module.op = original


def test_session_migrations_round_trip_and_preserve_history() -> None:
    engine = create_engine(PG_URL)
    schema = f"session_lifecycle_{uuid4().hex}"
    try:
        with engine.begin() as connection:
            connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            for migration in MIGRATIONS:
                _apply(connection, migration, "upgrade")

            tables = set(inspect(connection).get_table_names(schema=schema))
            assert tables == {"agent_projects", "agent_sessions", "agent_session_runs"}
            assert {
                column["name"] for column in inspect(connection).get_columns("agent_session_runs")
            } == {"id", "tenant_id", "user_id", "session_id", "run_id", "created_at"}

            now = datetime.now(UTC)
            connection.execute(
                text(
                    "INSERT INTO agent_projects "
                    "(id,tenant_id,owner_user_id,name,archived,created_at) "
                    "VALUES ('p','t','u','P',false,:now)"
                ),
                {"now": now},
            )
            connection.execute(
                text(
                    "INSERT INTO agent_sessions "
                    "(id,tenant_id,owner_user_id,project_id,title,archived,created_at) "
                    "VALUES ('s','t','u','p','S',false,:now)"
                ),
                {"now": now},
            )
            connection.execute(
                text(
                    "INSERT INTO agent_session_runs "
                    "(id,tenant_id,user_id,session_id,run_id,created_at) "
                    "VALUES ('a','t','u','s','r',:now)"
                ),
                {"now": now},
            )

            for statement in (
                "INSERT INTO agent_sessions "
                "(id,tenant_id,owner_user_id,project_id,title,archived,created_at) "
                "VALUES ('cross-session','t','other','p','bad',false,now())",
                "DELETE FROM agent_projects WHERE id='p'",
                "DELETE FROM agent_sessions WHERE id='s'",
                "INSERT INTO agent_session_runs "
                "(id,tenant_id,user_id,session_id,run_id,created_at) "
                "VALUES ('cross','t','other','s','r2',now())",
                "INSERT INTO agent_session_runs "
                "(id,tenant_id,user_id,session_id,run_id,created_at) "
                "VALUES ('duplicate','t','u','s','r',now())",
            ):
                with pytest.raises(IntegrityError), connection.begin_nested():
                    connection.execute(text(statement))

            with pytest.raises(RuntimeError, match="contains durable history"):
                _apply(connection, MIGRATIONS[-1], "downgrade")

            connection.execute(text("DELETE FROM agent_session_runs"))
            connection.execute(text("DELETE FROM agent_sessions"))
            connection.execute(text("DELETE FROM agent_projects"))
            for migration in reversed(MIGRATIONS):
                _apply(connection, migration, "downgrade")
            assert inspect(connection).get_table_names(schema=schema) == []
    finally:
        with engine.begin() as connection:
            connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        engine.dispose()
