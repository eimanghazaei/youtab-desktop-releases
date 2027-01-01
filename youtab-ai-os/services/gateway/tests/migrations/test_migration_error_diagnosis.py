"""A migration's error report must come from the database, not from a guess.

0064 reported *"destination row already exists"* for every row it could not
move. For 727 chat rows the real error was a foreign-key violation from four
composite ``(child_key, tenant_id)`` keys. The reason string was a constant
chosen from whether a retry had happened, and that one mislabel is why nobody
read the constraints for a full deploy cycle.

Every case below is produced by a **real constraint on a real table** — the
``users`` foreign key and the primary key on ``cognitive_layer_flags`` — and not
by constructing an exception object. A hand-built error would prove that the
string formatting works, which was never the thing that was broken: what was
broken was that the code never looked at the error at all.

PostgreSQL only: ``pgcode`` and ``diag`` are psycopg2's, and the constraints that
produce the distinction are PostgreSQL's. CI runs PostgreSQL, where these MUST
pass.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from app.db.database import engine as app_engine
from app.db.migration_errors import SQLSTATE_MEANING, diagnose, write

_PG_ONLY = pytest.mark.skipif(
    app_engine.dialect.name != "postgresql",
    reason=(
        "pgcode and diag are psycopg2's, and the constraints that produce the "
        "distinction are PostgreSQL's. CI runs PostgreSQL, where these MUST pass."
    ),
)

#: Prefixed so a leaked row is identifiable and can never match real data.
P = "zzdiag_"


@pytest.fixture()
def conn():
    """A connection whose transaction is always rolled back."""
    with app_engine.connect() as connection:
        transaction = connection.begin()
        try:
            yield connection
        finally:
            transaction.rollback()


def _provoke(conn, sql: str, params: dict) -> Exception:
    """Run a statement that must fail, and hand back the real driver error."""
    savepoint = conn.begin_nested()
    try:
        conn.execute(sa.text(sql), params)
    except sa.exc.IntegrityError as exc:
        return exc
    else:  # pragma: no cover - each caller's constraint is asserted to exist
        pytest.fail(f"the constraint did not refuse: {sql}")
    finally:
        savepoint.rollback()


@_PG_ONLY
def test_a_foreign_key_violation_is_named_as_one(conn):
    """The error 0064 mislabelled, on a real foreign key."""
    exc = _provoke(
        conn,
        "INSERT INTO cognitive_layer_flags (tenant_id, flag_name, enabled, "
        "updated_by_user_id) VALUES ('_platform', 'sovereignty_only', true, :u)",
        {"u": f"{P}nobody"},
    )
    described = diagnose(exc)

    assert "foreign-key violation" in described, described
    assert "cognitive_layer_flags" in described, described
    assert "already exists" not in described, "0064's misdiagnosis survived"


@_PG_ONLY
def test_a_unique_violation_is_named_as_one(conn):
    """The error 0064 *claimed*, so the two cannot be conflated."""
    for tenant in ("_platform", "_public"):
        conn.execute(
            sa.text(
                "INSERT INTO cognitive_layer_flags (tenant_id, flag_name, enabled) "
                "VALUES (:t, 'sovereignty_only', true)"
            ),
            {"t": tenant},
        )
    exc = _provoke(
        conn,
        "UPDATE cognitive_layer_flags SET tenant_id = '_platform' WHERE tenant_id = '_public'",
        {},
    )
    described = diagnose(exc)

    assert "unique violation" in described, described
    assert "pk_cognitive_layer_flags" in described, described
    assert "foreign-key" not in described, "a duplicate destination was called an FK violation"


@_PG_ONLY
def test_the_two_descriptions_are_not_the_same_string(conn):
    """The whole point, asserted directly.

    Each test above could pass against a function that returned a constant
    containing both phrases. This is the one that cannot.
    """
    fk = diagnose(
        _provoke(
            conn,
            "INSERT INTO cognitive_layer_flags (tenant_id, flag_name, enabled, "
            "updated_by_user_id) VALUES ('_platform', 'cognitive_loop_enabled', true, :u)",
            {"u": f"{P}ghost"},
        )
    )
    conn.execute(
        sa.text(
            "INSERT INTO cognitive_layer_flags (tenant_id, flag_name, enabled) "
            "VALUES ('_platform', 'cognitive_loop_enabled', true), "
            "('_public', 'cognitive_loop_enabled', true)"
        )
    )
    unique = diagnose(
        _provoke(
            conn,
            "UPDATE cognitive_layer_flags SET tenant_id = '_platform' "
            "WHERE tenant_id = '_public'",
            {},
        )
    )
    assert fk != unique, f"both violations describe identically: {fk!r}"


@_PG_ONLY
def test_a_not_null_violation_is_named_as_one(conn):
    """A third code, so the table is a lookup rather than a two-way branch."""
    described = diagnose(
        _provoke(
            conn,
            "INSERT INTO cognitive_layer_flags (tenant_id, flag_name, enabled) "
            "VALUES ('_platform', 'sovereignty_only', NULL)",
            {},
        )
    )
    assert "not-null violation" in described, described


@_PG_ONLY
def test_a_check_violation_is_named_as_one(conn):
    """The fourth code, from the known-flag CHECK on the same table."""
    described = diagnose(
        _provoke(
            conn,
            "INSERT INTO cognitive_layer_flags (tenant_id, flag_name, enabled) "
            "VALUES ('_platform', :f, true)",
            {"f": f"{P}not_a_flag"},
        )
    )
    assert "check violation" in described, described
    assert "ck_cognitive_layer_flags_known_flag" in described, described


def test_an_unrecognised_sqlstate_keeps_its_code():
    """An unknown failure must not be folded into a generic label.

    Guessing is what did the damage, so a code this module does not recognise has
    to survive into the message for whoever reads the deploy log.
    """

    class _Diag:
        constraint_name = "some_constraint"
        message_detail = None

    class _Orig:
        pgcode = "23P01"  # exclusion_violation — deliberately not in the table
        diag = _Diag()

    class _Exc(Exception):
        orig = _Orig()

    described = diagnose(_Exc())
    assert "23P01" in described, described
    assert "on some_constraint" in described, described


def test_diagnosing_something_that_is_not_a_driver_error_does_not_raise():
    """A diagnostic that fails while diagnosing is worse than a vague one."""
    described = diagnose(RuntimeError("no orig attribute here"))
    assert "unknown" in described, described


def test_every_sqlstate_in_the_table_is_a_distinct_phrase():
    """Four codes, four meanings. A duplicated phrase silently conflates two."""
    assert len(set(SQLSTATE_MEANING.values())) == len(SQLSTATE_MEANING), SQLSTATE_MEANING
    for code in ("23502", "23503", "23505", "23514"):
        assert code in SQLSTATE_MEANING, f"{code} is not classified"


@_PG_ONLY
def test_write_reports_the_real_error_and_says_what_it_was_doing(conn):
    """``write`` is the wrapper that makes the correct report unavoidable."""
    for tenant in ("_platform", "_public"):
        conn.execute(
            sa.text(
                "INSERT INTO cognitive_layer_flags (tenant_id, flag_name, enabled) "
                "VALUES (:t, 'sovereignty_only', true)"
            ),
            {"t": tenant},
        )
    savepoint = conn.begin_nested()
    with pytest.raises(RuntimeError) as excinfo:
        write(
            conn,
            "UPDATE cognitive_layer_flags SET tenant_id = :dest WHERE tenant_id = :src",
            {"dest": "_platform", "src": "_public"},
            "moving the shared flag to '_platform'",
        )
    savepoint.rollback()

    message = str(excinfo.value)
    assert "moving the shared flag to '_platform'" in message, message
    assert "unique violation" in message, message
    assert "pk_cognitive_layer_flags" in message, message
    assert "needs a decision, not a retry" in message, message
    assert isinstance(
        excinfo.value.__cause__, sa.exc.IntegrityError
    ), "the original error was discarded, so the traceback is gone"


@_PG_ONLY
def test_write_is_transparent_when_the_statement_succeeds(conn):
    """It must not swallow, alter or re-order a statement that works."""
    write(
        conn,
        "INSERT INTO cognitive_layer_flags (tenant_id, flag_name, enabled) "
        "VALUES (:t, 'sovereignty_only', :e)",
        {"t": "_platform", "e": False},
        "seeding a flag",
    )
    row = conn.execute(
        sa.text(
            "SELECT tenant_id, enabled FROM cognitive_layer_flags "
            "WHERE tenant_id = '_platform' AND flag_name = 'sovereignty_only'"
        )
    ).one()
    assert tuple(row) == ("_platform", False), row


@_PG_ONLY
def test_write_does_not_catch_errors_that_are_not_integrity_violations(conn):
    """A typo in a migration must surface as itself, not as a data conflict."""
    savepoint = conn.begin_nested()
    with pytest.raises(sa.exc.ProgrammingError):
        write(conn, "UPDATE no_such_table_zzdiag SET x = 1", {}, "a statement with a typo")
    savepoint.rollback()
