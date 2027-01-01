"""ADR-0047 — migration 0072 proven in isolation on real PostgreSQL (ND-12).

0082 chains off ``0086_embedding_identity`` in the CP-02 chain,
so ``alembic upgrade head`` resolves it in-tree; the full stack proof runs
on CI against real PostgreSQL. This test additionally drives the migration
module's ``upgrade()`` / ``downgrade()`` directly against a throwaway
database, proving:

* ``upgrade()`` makes ``agent_definitions.tool_acl`` nullable and
  rewrites historical inert ``[]`` to SQL ``NULL`` (inherit), leaving a
  populated allow-list untouched;
* ``downgrade()`` restores ``NOT NULL`` and collapses ``NULL`` back to
  ``[]`` — a reversible pair (ND-12).

Set ``TOOLX_PG_URL`` to a dedicated database (never a shared one — this
DDL rewrites ``agent_definitions``) to run it; it is skipped otherwise.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

PG_URL = os.environ.get("TOOLX_PG_URL")

pytestmark = pytest.mark.skipif(
    not PG_URL, reason="needs a dedicated PostgreSQL (set TOOLX_PG_URL)"
)

_MIG_PATH = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "0087_tool_acl_nullable_inherit.py"
)


def _load_migration():
    spec = importlib.util.spec_from_file_location("_mig0072", _MIG_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _bind_op(module, conn, monkeypatch):
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext

    ctx = MigrationContext.configure(conn)
    monkeypatch.setattr(module, "op", Operations(ctx))


def _is_nullable(conn) -> str:
    return conn.execute(
        text(
            "SELECT is_nullable FROM information_schema.columns "
            "WHERE table_name='agent_definitions' AND column_name='tool_acl'"
        )
    ).scalar()


def test_upgrade_backfills_empty_to_null_and_downgrade_reverses(monkeypatch):
    mig = _load_migration()
    engine = create_engine(PG_URL)

    # Pre-migration shape: NOT NULL tool_acl, one inert [] planner, a
    # populated research row, and a second [] row.
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS agent_definitions CASCADE"))
        conn.execute(
            text(
                "CREATE TABLE agent_definitions ("
                "id varchar PRIMARY KEY, name varchar, tool_acl json NOT NULL)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO agent_definitions (id, name, tool_acl) VALUES "
                "('1','planner','[]'::json), "
                "('2','research','[\"rag.search\"]'::json), "
                "('3','other','[]'::json)"
            )
        )

    with engine.connect() as conn:
        assert _is_nullable(conn) == "NO"

    # --- upgrade ---
    with engine.begin() as conn:
        _bind_op(mig, conn, monkeypatch)
        mig.upgrade()

    with engine.connect() as conn:
        assert _is_nullable(conn) == "YES"
        rows = dict(
            conn.execute(
                text("SELECT name, tool_acl::text FROM agent_definitions ORDER BY id")
            ).all()
        )
        # Historical inert [] became NULL/inherit.
        assert rows["planner"] is None
        assert rows["other"] is None
        # A populated allow-list is untouched.
        assert rows["research"] == '["rag.search"]'

    # --- downgrade ---
    with engine.begin() as conn:
        _bind_op(mig, conn, monkeypatch)
        mig.downgrade()

    with engine.connect() as conn:
        assert _is_nullable(conn) == "NO"
        rows = dict(
            conn.execute(
                text("SELECT name, tool_acl::text FROM agent_definitions ORDER BY id")
            ).all()
        )
        # NULL collapsed back to [] — the reversible pair (ND-12).
        assert rows["planner"] == "[]"
        assert rows["research"] == '["rag.search"]'

    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS agent_definitions CASCADE"))
    engine.dispose()
