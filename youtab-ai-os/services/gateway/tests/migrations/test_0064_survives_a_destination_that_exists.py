"""Migration 0064 must not abort because one row's destination is taken.

It did. On production, at the `cognitive_layer_flags` step:

    duplicate key value violates unique constraint "pk_cognitive_layer_flags"
    DETAIL:  Key (tenant_id, flag_name)=(_platform, youtab_chat_enabled) already exists

The table is keyed on `(tenant_id, flag_name)`. The gateway's own startup writes
`(_platform, youtab_chat_enabled)`, and a stale `_public` copy of the same flag
collided with it. One row aborted the whole transaction, so **nothing** moved —
1,481 rows stayed in the shared tenant and the deploy failed in RUN_MIGRATIONS.

The migration had assumed every destination was free. These pin that it no
longer does, and that what cannot move is reported rather than fatal.

PostgreSQL only, and not as a convenience: the retry addresses rows by `ctid`,
which SQLite does not have, and the failure being reproduced is a Postgres
unique-constraint violation inside a transaction.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from app.db.database import engine as app_engine

_PG_ONLY = pytest.mark.skipif(
    app_engine.dialect.name != "postgresql",
    reason=(
        "the retry addresses rows by ctid, which is PostgreSQL-only, and the "
        "defect is a unique-constraint violation aborting a transaction. "
        "CI runs PostgreSQL, where these MUST pass."
    ),
)

MIGRATION = Path(__file__).resolve().parents[2] / "alembic/versions/0064_evict_the_shared_tenant.py"


def load_migration():
    spec = importlib.util.spec_from_file_location("mig_0064", MIGRATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def conn():
    with app_engine.connect() as connection:
        transaction = connection.begin()
        try:
            yield connection
        finally:
            transaction.rollback()


@_PG_ONLY
def test_a_taken_destination_does_not_abort_the_whole_move(conn):
    """Production's exact shape: a flag the platform already has."""
    mig = load_migration()
    conn.execute(
        sa.text(
            "CREATE TEMP TABLE clf (tenant_id text NOT NULL, flag_name text NOT NULL, "
            "CONSTRAINT pk_clf PRIMARY KEY (tenant_id, flag_name)) ON COMMIT DROP"
        )
    )
    conn.execute(
        sa.text(
            "INSERT INTO clf VALUES ('_platform','chat'), ('_public','chat'), ('_public','other')"
        )
    )

    blocked = mig._move(
        conn,
        "clf",
        "tenant_id",
        'UPDATE "clf" SET "tenant_id" = :platform WHERE "tenant_id" = :shared',
        {"platform": "_platform", "shared": "_public"},
    )

    rows = dict(conn.execute(sa.text("SELECT flag_name, tenant_id FROM clf ORDER BY 1")).fetchall())
    assert blocked == 1, "the collision was not counted"
    assert rows["other"] == "_platform", "a row that could move was left behind"
    assert rows["chat"] == "_public", "a colliding row was moved on top of an existing one"


@_PG_ONLY
def test_the_plain_update_really_does_fail(conn):
    """The positive control. Without it the test above proves only that some
    code ran, not that it survives the thing that broke production."""
    conn.execute(
        sa.text(
            "CREATE TEMP TABLE clf2 (tenant_id text NOT NULL, flag_name text NOT NULL, "
            "PRIMARY KEY (tenant_id, flag_name)) ON COMMIT DROP"
        )
    )
    conn.execute(sa.text("INSERT INTO clf2 VALUES ('_platform','chat'), ('_public','chat')"))

    with pytest.raises(sa.exc.IntegrityError):
        conn.execute(sa.text("UPDATE clf2 SET tenant_id='_platform' WHERE tenant_id='_public'"))


@_PG_ONLY
def test_a_joined_move_qualifies_its_row_address(conn):
    """`UPDATE t AS child ... FROM parent` puts `ctid` on both sides.

    Unqualified, the retry raised `AmbiguousColumn` — a second defect, on the
    path that carries the 741 Chat rows, which the first fix would have shipped.
    """
    mig = load_migration()
    conn.execute(
        sa.text(
            "CREATE TEMP TABLE thr (id text PRIMARY KEY, tenant_id text NOT NULL, "
            "owner_user_id text) ON COMMIT DROP"
        )
    )
    conn.execute(
        sa.text(
            "CREATE TEMP TABLE msg (id text PRIMARY KEY, tenant_id text NOT NULL, "
            "thread_id text NOT NULL) ON COMMIT DROP"
        )
    )
    conn.execute(sa.text("CREATE UNIQUE INDEX ON msg (tenant_id, thread_id)"))
    conn.execute(sa.text("INSERT INTO thr VALUES ('t1','_public','u1')"))
    conn.execute(sa.text("INSERT INTO msg VALUES ('m1','_public','t1'), ('m2','org_u1','t1')"))

    sql = (
        'UPDATE "msg" AS child SET "tenant_id" = :prefix || parent."owner_user_id" '
        'FROM "thr" AS parent '
        'WHERE child."thread_id" = parent."id" AND child."tenant_id" = :shared '
        'AND parent."owner_user_id" IS NOT NULL'
    )
    params = {"prefix": "org_", "shared": "_public"}

    blocked = mig._move(conn, "msg", "tenant_id", sql, params, alias="child")
    assert blocked == 1

    with pytest.raises(sa.exc.ProgrammingError):
        # The same call without the alias, which is what shipped first.
        mig._move(conn, "msg", "tenant_id", sql, params)


@_PG_ONLY
def test_a_row_whose_owner_is_unknown_is_left_alone(conn):
    """Never guessed at. A chat message whose thread has no owner stays put."""
    mig = load_migration()
    conn.execute(
        sa.text(
            "CREATE TEMP TABLE thr2 (id text PRIMARY KEY, tenant_id text NOT NULL, "
            "owner_user_id text) ON COMMIT DROP"
        )
    )
    conn.execute(
        sa.text(
            "CREATE TEMP TABLE msg2 (id text PRIMARY KEY, tenant_id text NOT NULL, "
            "thread_id text NOT NULL) ON COMMIT DROP"
        )
    )
    conn.execute(sa.text("INSERT INTO thr2 VALUES ('t1','_public','u1'), ('t2','_public',NULL)"))
    conn.execute(sa.text("INSERT INTO msg2 VALUES ('m1','_public','t1'), ('m2','_public','t2')"))

    mig._move(
        conn,
        "msg2",
        "tenant_id",
        'UPDATE "msg2" AS child SET "tenant_id" = :prefix || parent."owner_user_id" '
        'FROM "thr2" AS parent '
        'WHERE child."thread_id" = parent."id" AND child."tenant_id" = :shared '
        'AND parent."owner_user_id" IS NOT NULL',
        {"prefix": "org_", "shared": "_public"},
        alias="child",
    )

    rows = dict(conn.execute(sa.text("SELECT id, tenant_id FROM msg2 ORDER BY id")).fetchall())
    assert rows["m1"] == "org_u1"
    assert rows["m2"] == "_public", "a message whose thread has no owner was given one"


@_PG_ONLY
def test_downgrade_preserves_the_row_restored_by_0067(conn, monkeypatch):
    """0067 restores `_public` before 0064 moves platform rows back."""
    mig = load_migration()
    flag = "youtab_chat_enabled"
    conn.execute(
        sa.text(
            "DELETE FROM cognitive_layer_flags WHERE tenant_id IN (:shared, :platform) "
            "AND flag_name = :flag"
        ),
        {"shared": mig.SHARED, "platform": mig.PLATFORM, "flag": flag},
    )
    conn.execute(
        sa.text(
            "INSERT INTO cognitive_layer_flags (tenant_id, flag_name, enabled) VALUES "
            "(:shared, :flag, true), (:platform, :flag, true)"
        ),
        {"shared": mig.SHARED, "platform": mig.PLATFORM, "flag": flag},
    )
    monkeypatch.setattr(mig.op, "get_bind", lambda: conn)

    mig.downgrade()

    tenants = (
        conn.execute(
            sa.text(
                "SELECT tenant_id FROM cognitive_layer_flags WHERE flag_name = :flag "
                "AND tenant_id IN (:shared, :platform)"
            ),
            {"shared": mig.SHARED, "platform": mig.PLATFORM, "flag": flag},
        )
        .scalars()
        .all()
    )
    assert tenants == [mig.SHARED]
