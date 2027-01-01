"""The last row is a deletion, so every guard around it is tested.

Deleting is the one thing in this sequence that cannot be undone by moving a
row back, so the migration carries two refusals and a rollback, and this file
exists to prove all three rather than to describe them.

The row is ``(_public, youtab_chat_enabled, enabled=true)`` — a duplicate of
one the platform tenant already has, which is why it could not be moved. It was
checked on production before authorization: no account and no session in the
shared tenant.

PostgreSQL only: the migration reads and deletes against a composite primary
key and the restore uses ``ON CONFLICT``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest
import sqlalchemy as sa
from app.db.database import engine as app_engine

_PG_ONLY = pytest.mark.skipif(
    app_engine.dialect.name != "postgresql",
    reason="composite-key delete and ON CONFLICT restore; CI runs PostgreSQL.",
)

MIGRATION = Path(__file__).resolve().parents[2] / "alembic/versions/0067_shared_tenant_is_empty.py"

SCHEMA = (
    "CREATE TEMP TABLE users (id text PRIMARY KEY, org_id text NOT NULL) ON COMMIT DROP",
    "CREATE TEMP TABLE user_sessions (id text PRIMARY KEY, org_id text NOT NULL) ON COMMIT DROP",
    "CREATE TEMP TABLE cognitive_layer_flags (tenant_id text NOT NULL, flag_name text NOT NULL, "
    "enabled boolean NOT NULL, CONSTRAINT pk_cognitive_layer_flags "
    "PRIMARY KEY (tenant_id, flag_name)) ON COMMIT DROP",
)


def load_migration():
    spec = importlib.util.spec_from_file_location("mig_0067", MIGRATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def conn():
    """Production's exact state: no accounts, one duplicate flag, enabled."""
    with app_engine.connect() as connection:
        transaction = connection.begin()
        try:
            for statement in SCHEMA:
                connection.execute(sa.text(statement))
            connection.execute(
                sa.text(
                    "INSERT INTO cognitive_layer_flags VALUES "
                    "('_platform','youtab_chat_enabled',true), "
                    "('_public','youtab_chat_enabled',true)"
                )
            )
            yield connection
        finally:
            transaction.rollback()


def flags(conn) -> list[tuple]:
    return [
        tuple(r)
        for r in conn.execute(
            sa.text("SELECT tenant_id, flag_name, enabled FROM cognitive_layer_flags ORDER BY 1, 2")
        ).fetchall()
    ]


def run(mig, conn, direction: str = "upgrade") -> None:
    with patch.object(mig.op, "get_bind", return_value=conn):
        getattr(mig, direction)()


@_PG_ONLY
def test_the_duplicate_goes_and_the_platform_keeps_its_own(conn):
    mig = load_migration()

    run(mig, conn)

    assert flags(conn) == [("_platform", "youtab_chat_enabled", True)]


@_PG_ONLY
def test_the_rollback_restores_the_value_it_had(conn):
    """Not a plausible value — the one that was there.

    A rollback that guessed `enabled` would be a behaviour change of its own:
    a flag switched on that was off, or the reverse.
    """
    mig = load_migration()
    before = flags(conn)

    run(mig, conn)
    run(mig, conn, "downgrade")

    assert flags(conn) == before


@_PG_ONLY
def test_it_refuses_while_an_account_is_still_in_the_shared_tenant(conn):
    """The state was checked by hand; the migration checks again at its own
    moment, because those are not the same moment. A deletion here would switch
    a customer's Chat off without telling them."""
    mig = load_migration()
    conn.execute(sa.text("INSERT INTO users VALUES ('u1','_public')"))

    with pytest.raises(RuntimeError, match="account"):
        run(mig, conn)

    assert ("_public", "youtab_chat_enabled", True) in flags(conn), "it deleted anyway"


@_PG_ONLY
def test_it_refuses_while_a_session_is_still_in_the_shared_tenant(conn):
    mig = load_migration()
    conn.execute(sa.text("INSERT INTO user_sessions VALUES ('s1','_public')"))

    with pytest.raises(RuntimeError, match="session"):
        run(mig, conn)


@_PG_ONLY
def test_it_refuses_a_row_it_was_not_written_against(conn):
    """If the value differs, the downgrade cannot restore it. Better to stop
    than to destroy something the rollback will get wrong."""
    mig = load_migration()
    conn.execute(
        sa.text("UPDATE cognitive_layer_flags SET enabled = false WHERE tenant_id = '_public'")
    )

    with pytest.raises(RuntimeError, match="downgrade restores"):
        run(mig, conn)

    assert ("_public", "youtab_chat_enabled", False) in flags(conn)


@_PG_ONLY
def test_a_flag_the_platform_does_not_have_is_not_deleted(conn):
    """Only copies are removed. A setting that exists nowhere else is a thing,
    not a duplicate, and losing it would be losing something."""
    mig = load_migration()
    conn.execute(sa.text("INSERT INTO cognitive_layer_flags VALUES ('_public','only_here',true)"))

    run(mig, conn)

    assert ("_public", "only_here", True) in flags(conn), "a non-duplicate was deleted"
    assert ("_public", "youtab_chat_enabled", True) not in flags(conn)
