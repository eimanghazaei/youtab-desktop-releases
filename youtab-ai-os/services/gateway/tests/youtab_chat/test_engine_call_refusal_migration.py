"""The spend-ledger constraint must accept refused, metered proposals."""

import importlib.util
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError


def test_refused_outcome_migration_preserves_existing_rows_and_downgrade_guard():
    path = (Path(__file__).resolve().parents[2] / "alembic/versions"
            / "0123_chat_refused_engine_call.py")
    spec = importlib.util.spec_from_file_location("refused_engine_call_migration", path)
    assert spec and spec.loader
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    target = os.environ.get("SIMORGH_5B3_DISPOSABLE_PG_DSN", "sqlite://")
    if target != "sqlite://":
        assert "@simorgh-5b3-pg:" in target and target.endswith("/simorgh_5b3")
    engine = create_engine(target)
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE youtab_chat_engine_call (id TEXT PRIMARY KEY, outcome TEXT NOT NULL, "
            "CONSTRAINT ck_youtab_chat_engine_call_outcome CHECK ("
            "outcome IN ('answered', 'cancelled', 'empty', 'failed', 'reasoning_only')))"
        ))
        conn.execute(text("INSERT INTO youtab_chat_engine_call VALUES ('old', 'answered')"))
        with patch.object(migration, "op", Operations(MigrationContext.configure(conn))):
            migration.upgrade()
            conn.execute(text("INSERT INTO youtab_chat_engine_call VALUES ('new', 'refused')"))
            assert conn.execute(text("SELECT COUNT(*) FROM youtab_chat_engine_call")).scalar_one() == 2
            with pytest.raises(RuntimeError, match="audit rows"):
                migration.downgrade()
            conn.execute(text("DELETE FROM youtab_chat_engine_call WHERE id = 'new'"))
            migration.downgrade()
            assert conn.execute(text(
                "SELECT outcome FROM youtab_chat_engine_call WHERE id = 'old'"
            )).scalar_one() == "answered"
            savepoint = conn.begin_nested()
            with pytest.raises(IntegrityError):
                conn.execute(text("INSERT INTO youtab_chat_engine_call VALUES ('late', 'refused')"))
            savepoint.rollback()
