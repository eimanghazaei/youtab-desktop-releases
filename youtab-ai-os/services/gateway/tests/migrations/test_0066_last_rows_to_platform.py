"""The last rows leave the shared tenant, and nothing else goes with them.

The risk in a final sweep is not that it misses rows. It is that it takes rows
it should not: "everything still in the shared tenant" would carry an audit row
that names a person, or an error event that belongs with a real call, into the
platform's own scope where nobody would look for it again.

So every condition here is narrower than "what is left", and these tests are
mostly about what must NOT move.

PostgreSQL only: the voice-call rule is a correlated NOT EXISTS against a
second table, and the audit rule turns on a NULL in a column SQLite would let
pass differently.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from app.db.database import engine as app_engine

_PG_ONLY = pytest.mark.skipif(
    app_engine.dialect.name != "postgresql",
    reason="correlated NOT EXISTS across tables; CI runs PostgreSQL, where these MUST pass.",
)

MIGRATION = Path(__file__).resolve().parents[2] / "alembic/versions/0066_last_rows_to_platform.py"

SCHEMA = (
    "CREATE TEMP TABLE auth_audit_log (id serial PRIMARY KEY, org_id text NOT NULL, "
    "user_id text) ON COMMIT DROP",
    "CREATE TEMP TABLE agent_definitions (id text PRIMARY KEY, tenant_id text NOT NULL, "
    "name text) ON COMMIT DROP",
    "CREATE TEMP TABLE voice_calls (id text PRIMARY KEY, tenant_id text NOT NULL, "
    "user_id text, status text NOT NULL) ON COMMIT DROP",
    "CREATE TEMP TABLE voice_call_events (id serial PRIMARY KEY, tenant_id text NOT NULL, "
    "call_id text, kind text) ON COMMIT DROP",
)

SEED = (
    "INSERT INTO auth_audit_log (org_id, user_id) VALUES "
    "('_public', NULL), ('_public', NULL), ('_public', 'someone')",
    "INSERT INTO agent_definitions VALUES ('a1','_public','coding'), ('a2','_public','planner')",
    "INSERT INTO voice_calls VALUES ('real','org_u1','u1','completed')",
    "INSERT INTO voice_call_events (tenant_id, call_id, kind) VALUES "
    "('_public','ghost','error'), ('_public','real','error')",
)

PARAMS = {"platform": "_platform", "shared": "_public"}


def load_migration():
    spec = importlib.util.spec_from_file_location("mig_0066", MIGRATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def conn():
    with app_engine.connect() as connection:
        transaction = connection.begin()
        try:
            for statement in SCHEMA + SEED:
                connection.execute(sa.text(statement))
            yield connection
        finally:
            transaction.rollback()


def run_moves(conn) -> None:
    """The migration's own statements, not a paraphrase of them."""
    for _label, statement in load_migration().MOVES:
        conn.execute(sa.text(statement), PARAMS)


@_PG_ONLY
def test_an_audit_row_that_names_a_person_is_not_swept_up(conn):
    """698 of these have no user. One that does belongs to somebody."""
    run_moves(conn)

    owned = conn.execute(
        sa.text("SELECT org_id FROM auth_audit_log WHERE user_id = 'someone'")
    ).scalar()
    assert owned == "_public", "an audit row belonging to a person was moved to the platform"


@_PG_ONLY
def test_the_ownerless_audit_rows_go_to_the_platform(conn):
    run_moves(conn)

    moved = conn.execute(
        sa.text("SELECT count(*) FROM auth_audit_log WHERE org_id = '_platform'")
    ).scalar()
    assert moved == 2


@_PG_ONLY
def test_an_error_event_whose_call_exists_stays_with_its_call(conn):
    """All 16 on production are orphans. One with a real parent is not ours to
    move: it belongs wherever that call belongs."""
    run_moves(conn)

    kept = conn.execute(
        sa.text("SELECT tenant_id FROM voice_call_events WHERE call_id = 'real'")
    ).scalar()
    assert kept == "_public", "an event was taken away from a call that exists"


@_PG_ONLY
def test_an_error_event_with_no_call_at_all_goes_to_the_platform(conn):
    run_moves(conn)

    orphan = conn.execute(
        sa.text("SELECT tenant_id FROM voice_call_events WHERE call_id = 'ghost'")
    ).scalar()
    assert orphan == "_platform"


@_PG_ONLY
def test_the_seeded_agents_go_to_the_platform(conn):
    """coding, planner and research share one created_at to the microsecond,
    which is a seed writing them in a single statement."""
    run_moves(conn)

    left = conn.execute(
        sa.text("SELECT count(*) FROM agent_definitions WHERE tenant_id = '_public'")
    ).scalar()
    assert left == 0


@_PG_ONLY
def test_the_conditions_are_narrower_than_the_shared_tenant(conn):
    """The property that matters, stated once.

    A sweep written as "everything left in the shared tenant" would pass every
    test above except this one, and would quietly move a person's audit row and
    a real call's event into a scope nobody reads.
    """
    run_moves(conn)

    remaining = conn.execute(
        sa.text(
            "SELECT count(*) FROM auth_audit_log WHERE org_id = '_public' "
            "UNION ALL SELECT count(*) FROM voice_call_events WHERE tenant_id = '_public'"
        )
    ).fetchall()
    assert [r[0] for r in remaining] == [1, 1], (
        "the sweep was not selective: it should leave exactly the owned audit row "
        "and the event whose call exists"
    )
