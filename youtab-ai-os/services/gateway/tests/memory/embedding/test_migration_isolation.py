"""The 0073 migration, proven in isolation (ADR-0052 expand-only rollback).

Rather than run the whole Alembic chain, this drives the migration's
``upgrade()``/``downgrade()`` directly against a dedicated PostgreSQL whose only
pre-state is the two vector-bearing base tables. That is the honest way to prove
the DDL in isolation; the full chain up/down is exercised separately on CI.

ND mapping:
* ND-06 — after upgrade, a new vector with a null space id is rejected.
* ND-12 — the migration is expand-only: a pre-existing (legacy) vector is never
  invalidated by upgrade and never destroyed by downgrade.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from psycopg2.errors import CheckViolation
from sqlalchemy.exc import IntegrityError

MIG_URL = os.environ.get("EMBED_MIG_DATABASE_URL", "")

pytestmark = pytest.mark.skipif(
    not MIG_URL.startswith("postgresql"),
    reason="migration isolation needs a dedicated PostgreSQL; set EMBED_MIG_DATABASE_URL",
)

_MIG_PATH = (
    Path(__file__).resolve().parents[3] / "alembic" / "versions" / "0086_embedding_identity.py"
)


def _load_migration():
    spec = importlib.util.spec_from_file_location("mig_0086_embedding_identity", _MIG_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(engine, module, fn_name: str) -> None:
    """Run one migration function with the module's ``op`` bound to ``engine``."""

    with engine.connect() as conn:
        ctx = MigrationContext.configure(conn)
        ops = Operations(ctx)
        original = module.op
        module.op = ops
        try:
            with conn.begin():
                getattr(module, fn_name)()
        finally:
            module.op = original


@pytest.fixture
def base_engine():
    eng = sa.create_engine(MIG_URL, future=True)
    with eng.begin() as c:
        # A clean pre-0073 world: just the two vector tables, minimal columns.
        for t in ("memory_episodic", "memory_reflective"):
            c.execute(sa.text(f"DROP TABLE IF EXISTS {t} CASCADE"))
        c.execute(sa.text("DROP TABLE IF EXISTS memory_embedding_identity CASCADE"))
        c.execute(sa.text("DROP TABLE IF EXISTS memory_embedding_reindex_cursor CASCADE"))
        for t in ("memory_episodic", "memory_reflective"):
            c.execute(sa.text(f"CREATE TABLE {t} (id text PRIMARY KEY, embedding json)"))
        # A legacy vector with no space column — the migration must not invalidate it.
        c.execute(
            sa.text(
                "INSERT INTO memory_episodic (id, embedding) VALUES ('legacy', '[0.1, 0.2]'::json)"
            )
        )
    yield eng
    with eng.begin() as c:
        for t in (
            "memory_embedding_reindex_cursor",
            "memory_embedding_identity",
            "memory_episodic",
            "memory_reflective",
        ):
            c.execute(sa.text(f"DROP TABLE IF EXISTS {t} CASCADE"))
    eng.dispose()


def _columns(engine, table) -> set[str]:
    insp = sa.inspect(engine)
    return {c["name"] for c in insp.get_columns(table)}


def _tables(engine) -> set[str]:
    return set(sa.inspect(engine).get_table_names())


def test_upgrade_is_expand_only_and_enforces_the_space_invariant(base_engine):
    module = _load_migration()

    # --- upgrade -----------------------------------------------------------
    _run(base_engine, module, "upgrade")

    assert "embedding_space_id" in _columns(base_engine, "memory_episodic")
    assert "embedding_space_id" in _columns(base_engine, "memory_reflective")
    assert {"memory_embedding_identity", "memory_embedding_reindex_cursor"} <= _tables(base_engine)

    # Legacy vector survived upgrade untouched (NOT VALID did not invalidate it).
    with base_engine.connect() as c:
        legacy = c.execute(
            sa.text("SELECT embedding, embedding_space_id FROM memory_episodic WHERE id='legacy'")
        ).one()
    assert legacy[0] == [0.1, 0.2]
    assert legacy[1] is None

    # ND-06: a NEW vector with a null space id is rejected by the constraint.
    with pytest.raises((IntegrityError, CheckViolation)), base_engine.begin() as c:
        c.execute(
            sa.text(
                "INSERT INTO memory_episodic (id, embedding, embedding_space_id) "
                "VALUES ('bad', '[1,2]'::json, NULL)"
            )
        )

    # A vector WITH a space id is accepted; a row with no vector is fine too.
    with base_engine.begin() as c:
        c.execute(
            sa.text(
                "INSERT INTO memory_episodic (id, embedding, embedding_space_id) "
                "VALUES ('ok', '[1,2]'::json, 'space-xyz')"
            )
        )
        c.execute(sa.text("INSERT INTO memory_episodic (id) VALUES ('novec')"))

    # --- downgrade ---------------------------------------------------------
    _run(base_engine, module, "downgrade")

    assert "embedding_space_id" not in _columns(base_engine, "memory_episodic")
    assert "embedding_space_id" not in _columns(base_engine, "memory_reflective")
    assert not (
        {"memory_embedding_identity", "memory_embedding_reindex_cursor"} & _tables(base_engine)
    )

    # ND-12: downgrade destroyed no vector — the legacy row and its vector remain.
    with base_engine.connect() as c:
        remaining = c.execute(
            sa.text("SELECT embedding FROM memory_episodic WHERE id='legacy'")
        ).one()
    assert remaining[0] == [0.1, 0.2]
