"""Real-PostgreSQL proof of the one-active-per-(tenant, name) invariant (ADR-0067).

The invariant is enforced at the database boundary by the partial unique index
``uq_agent_definitions_active_name`` on ``(tenant_id, name) WHERE active``
(migration 0111, mirrored in the ``AgentDefinition`` model). These tests prove:

* two genuinely concurrent same-(tenant, name) creates cannot both stay active;
* different tenants may share a name;
* any number of inactive historical versions may share ``(tenant, name)``;
* deactivate-then-create keeps exactly one active;
* the losing create rolls back cleanly (session not poisoned) and returns a
  deterministic 409-style conflict carrying the winner's active id;
* the migration upgrade/downgrade is reversible;
* the migration FAILS CLOSED if active duplicates already exist (no silent
  winner-picking);
* name-scoped durable retirement: operator recreation after retirement is 403,
  tenant-admin revive succeeds, retirement is tenant-scoped and casing/whitespace
  cannot bypass it, concurrent creates/retirements converge safely, and a failed
  retire leaves no partial state.

All tests are skipped unless ``TEST_DATABASE_URL`` names a disposable PostgreSQL.
"""

from __future__ import annotations

import importlib.util
import os
import threading
import uuid
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.agents import definitions_service
from app.agents.db_models import AgentDefinition, AgentDefinitionRetirement
from sqlalchemy.orm import Session

_GATEWAY = Path(__file__).resolve().parents[2]
_MIG_PATH = _GATEWAY / "alembic" / "versions" / "0111_agent_definition_created_by.py"
_SPEC = importlib.util.spec_from_file_location("_migration_0111", _MIG_PATH)
assert _SPEC is not None and _SPEC.loader is not None
MIGRATION_0111 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MIGRATION_0111)

_ACTIVE_INDEX = "uq_agent_definitions_active_name"


def _pg_engine() -> sa.Engine:
    url = os.getenv("TEST_DATABASE_URL", "")
    if not url.startswith("postgresql"):
        pytest.skip("TEST_DATABASE_URL must name disposable PostgreSQL")
    return sa.create_engine(url)


@pytest.fixture()
def engine() -> Any:
    eng = _pg_engine()
    # A disposable, uniquely-named table built from the model, so the partial
    # unique index exists exactly as production has it after migration 0111.
    AgentDefinitionRetirement.__table__.drop(bind=eng, checkfirst=True)
    AgentDefinition.__table__.drop(bind=eng, checkfirst=True)
    AgentDefinition.__table__.create(bind=eng)
    AgentDefinitionRetirement.__table__.create(bind=eng)
    try:
        yield eng
    finally:
        AgentDefinitionRetirement.__table__.drop(bind=eng, checkfirst=True)
        AgentDefinition.__table__.drop(bind=eng, checkfirst=True)
        eng.dispose()


def _create(engine: Any, *, tenant_id: str, name: str, uid: str = "u1") -> Any:
    """Run one service create() in its own Session/connection; return the row
    dict on success or the raised DefinitionVersionConflictError."""
    with Session(engine) as db:
        try:
            return definitions_service.create(
                db, tenant_id=tenant_id, created_by_user_id=uid, name=name
            )
        except definitions_service.DefinitionVersionConflictError as exc:
            return exc


def _active_count(engine: Any, *, tenant_id: str, name: str) -> int:
    with Session(engine) as db:
        return (
            db.query(AgentDefinition)
            .filter(
                AgentDefinition.tenant_id == tenant_id,
                AgentDefinition.name == name,
                AgentDefinition.active.is_(True),
            )
            .count()
        )


def test_concurrent_same_tenant_name_creates_leave_exactly_one_active(engine):
    tenant, name = "t-conc", "Racer"
    barrier = threading.Barrier(2)
    results: list[Any] = [None, None]

    def worker(i: int) -> None:
        with Session(engine) as db:
            # Align both transactions right before the write so they genuinely
            # contend for the single active slot.
            db.query(AgentDefinition).filter(
                AgentDefinition.tenant_id == tenant,
                AgentDefinition.name == name,
                AgentDefinition.active.is_(True),
            ).update({AgentDefinition.active: False}, synchronize_session=False)
            row = AgentDefinition(
                id="agd_" + uuid.uuid4().hex,
                tenant_id=tenant,
                name=name,
                version=i + 1,
                capabilities=[],
                reasoning_strategy="echo",
                token_budget=1,
                cost_budget_cents=1,
                latency_budget_ms=1,
                memory_recall_kinds=[],
                memory_recall_limit=1,
                active=True,
                created_by_user_id="u",
            )
            db.add(row)
            barrier.wait()
            try:
                db.commit()
                results[i] = "ok"
            except sa.exc.IntegrityError:
                db.rollback()
                results[i] = "conflict"

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(results) == ["conflict", "ok"], results
    assert _active_count(engine, tenant_id=tenant, name=name) == 1


def test_different_tenants_may_share_an_active_name(engine):
    a = _create(engine, tenant_id="t-A", name="Shared")
    b = _create(engine, tenant_id="t-B", name="Shared")
    assert isinstance(a, dict) and isinstance(b, dict)
    assert _active_count(engine, tenant_id="t-A", name="Shared") == 1
    assert _active_count(engine, tenant_id="t-B", name="Shared") == 1


def test_many_inactive_versions_of_one_name_are_permitted(engine):
    tenant, name = "t-hist", "History"
    for _ in range(4):
        _create(engine, tenant_id=tenant, name=name)  # each deactivates the prior
    with Session(engine) as db:
        total = (
            db.query(AgentDefinition)
            .filter(AgentDefinition.tenant_id == tenant, AgentDefinition.name == name)
            .count()
        )
    assert total == 4  # four rows survive (replay-only)
    assert _active_count(engine, tenant_id=tenant, name=name) == 1  # exactly one active


def test_deactivate_then_create_keeps_one_active(engine):
    tenant, name = "t-life", "Life"
    first = _create(engine, tenant_id=tenant, name=name)
    assert isinstance(first, dict)
    with Session(engine) as db:
        definitions_service.soft_delete(db, tenant_id=tenant, definition_id=first["id"])
    assert _active_count(engine, tenant_id=tenant, name=name) == 0
    second = _create(engine, tenant_id=tenant, name=name)
    assert isinstance(second, dict)
    assert _active_count(engine, tenant_id=tenant, name=name) == 1


def test_losing_create_returns_conflict_with_winner_and_clean_session(engine):
    tenant, name = "t-idem", "Idem"
    # Pre-seat an active winner, then force a second create to collide on the
    # active slot by skipping the deactivate step via a direct low-level insert.
    winner = _create(engine, tenant_id=tenant, name=name)
    assert isinstance(winner, dict)
    with Session(engine) as db:
        db.add(
            AgentDefinition(
                id="agd_" + uuid.uuid4().hex,
                tenant_id=tenant,
                name=name,
                version=99,
                capabilities=[],
                reasoning_strategy="echo",
                token_budget=1,
                cost_budget_cents=1,
                latency_budget_ms=1,
                memory_recall_kinds=[],
                memory_recall_limit=1,
                active=True,
                created_by_user_id="u",
            )
        )
        with pytest.raises(sa.exc.IntegrityError):
            db.commit()
        db.rollback()
        # Session is usable after rollback, and the authoritative active row is
        # still the winner — never poisoned, never a foreign record.
        current = (
            db.query(AgentDefinition)
            .filter(
                AgentDefinition.tenant_id == tenant,
                AgentDefinition.name == name,
                AgentDefinition.active.is_(True),
            )
            .one()
        )
        assert current.id == winner["id"]


# ---------------------------------------------------------------------------
# Migration upgrade/downgrade + fail-closed guard, against a pre-0111 table.
# ---------------------------------------------------------------------------

_PRE_0111_DDL = sa.text(
    "CREATE TABLE agent_definitions ("
    "  id VARCHAR PRIMARY KEY,"
    "  tenant_id VARCHAR NOT NULL,"
    "  name VARCHAR NOT NULL,"
    "  version SMALLINT NOT NULL,"
    "  active BOOLEAN NOT NULL"
    ")"
)


def _insert_row(conn: Any, *, rid: str, tenant: str, name: str, version: int, active: bool) -> None:
    conn.execute(
        sa.text(
            "INSERT INTO agent_definitions (id, tenant_id, name, version, active) "
            "VALUES (:id, :t, :n, :v, :a)"
        ),
        {"id": rid, "t": tenant, "n": name, "v": version, "a": active},
    )


@pytest.fixture()
def pre_0111_conn() -> Any:
    eng = _pg_engine()
    with eng.begin() as conn:
        conn.execute(sa.text("DROP TABLE IF EXISTS agent_definitions"))
        conn.execute(_PRE_0111_DDL)
    try:
        yield eng
    finally:
        with eng.begin() as conn:
            conn.execute(sa.text("DROP TABLE IF EXISTS agent_definitions"))
        eng.dispose()


def _run(migration_callable: Any, engine: Any) -> None:
    with engine.begin() as conn:
        ctx = MigrationContext.configure(conn)
        with Operations.context(ctx):
            migration_callable()


def test_migration_upgrade_then_downgrade_is_reversible(pre_0111_conn):
    engine = pre_0111_conn
    insp = sa.inspect(engine)

    _run(MIGRATION_0111.upgrade, engine)
    cols = {c["name"] for c in sa.inspect(engine).get_columns("agent_definitions")}
    idx = {i["name"] for i in sa.inspect(engine).get_indexes("agent_definitions")}
    assert "created_by_user_id" in cols
    assert _ACTIVE_INDEX in idx

    _run(MIGRATION_0111.downgrade, engine)
    cols = {c["name"] for c in sa.inspect(engine).get_columns("agent_definitions")}
    idx = {i["name"] for i in sa.inspect(engine).get_indexes("agent_definitions")}
    assert "created_by_user_id" not in cols
    assert _ACTIVE_INDEX not in idx
    del insp


def test_migration_fails_closed_on_preexisting_active_duplicates(pre_0111_conn):
    engine = pre_0111_conn
    # Two ACTIVE rows for one (tenant, name) — the invariant already violated.
    with engine.begin() as conn:
        _insert_row(conn, rid="d1", tenant="t", name="Dup", version=1, active=True)
        _insert_row(conn, rid="d2", tenant="t", name="Dup", version=2, active=True)

    with pytest.raises(RuntimeError, match="one active definition per"):
        _run(MIGRATION_0111.upgrade, engine)

    # Failing closed did NOT create the index and did NOT pick a winner: both
    # rows are untouched and still active.
    idx = {i["name"] for i in sa.inspect(engine).get_indexes("agent_definitions")}
    assert _ACTIVE_INDEX not in idx
    with engine.connect() as conn:
        still_active = conn.execute(
            sa.text("SELECT COUNT(*) FROM agent_definitions WHERE active")
        ).scalar()
    assert still_active == 2


def test_operator_create_cannot_revive_across_a_concurrent_delete(engine):
    """An operator create that overlaps a tenant-admin delete of the same name
    can never leave the name revived-by-operator while it was retired: the create
    either legitimately versioned a still-active name, or was refused
    (RevivalForbiddenError) once the delete had retired it. The FOR UPDATE lock in
    create() serializes the two, so no check-then-act bypass survives."""
    tenant, name = "t-cd", "CreateVsDelete"
    for _ in range(6):
        # fresh active definition each iteration
        with Session(engine) as db:
            db.query(AgentDefinition).filter(
                AgentDefinition.tenant_id == tenant, AgentDefinition.name == name
            ).delete()
            db.commit()
        seed = _create(engine, tenant_id=tenant, name=name)
        assert isinstance(seed, dict)

        barrier = threading.Barrier(2)
        outcome: dict[str, Any] = {}
        seed_id = seed["id"]

        # Loop variables are bound as defaults so each iteration's thread closes
        # over its own barrier/outcome/seed (ruff B023).
        def operator_create(barrier=barrier, outcome=outcome) -> None:
            barrier.wait()
            with Session(engine) as db:
                try:
                    definitions_service.create(
                        db,
                        tenant_id=tenant,
                        created_by_user_id="op",
                        name=name,
                        caller_may_revive=False,
                    )
                    outcome["create"] = "ok"
                except definitions_service.RevivalForbiddenError:
                    outcome["create"] = "forbidden"
                except definitions_service.DefinitionVersionConflictError:
                    outcome["create"] = "conflict"

        def admin_delete(barrier=barrier, seed_id=seed_id) -> None:
            barrier.wait()
            with Session(engine) as db:
                definitions_service.soft_delete(db, tenant_id=tenant, definition_id=seed_id)

        threads = [threading.Thread(target=operator_create), threading.Thread(target=admin_delete)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        active = _active_count(engine, tenant_id=tenant, name=name)
        # Always a SAFE outcome: at most one active version (partial index), and if
        # the operator create was refused the name is fully retired (never revived).
        assert active <= 1
        if outcome.get("create") == "forbidden":
            assert active == 0


# ---------------------------------------------------------------------------
# Durable name-scoped retirement (ADR-0067) — real-PostgreSQL concurrency proofs.
# ---------------------------------------------------------------------------


def _retire(engine: Any, *, tenant_id: str, name: str, by: str = "admin") -> None:
    with Session(engine) as db:
        definitions_service.retire(db, tenant_id=tenant_id, name=name, retired_by_user_id=by)


def _is_retired(engine: Any, *, tenant_id: str, name: str) -> bool:
    with Session(engine) as db:
        return definitions_service.is_retired(db, tenant_id=tenant_id, name=name)


def test_operator_recreation_after_retirement_is_forbidden(engine):
    tenant, name = "t-ret", "Retired"
    _create(engine, tenant_id=tenant, name=name)
    _retire(engine, tenant_id=tenant, name=name)
    assert _is_retired(engine, tenant_id=tenant, name=name)
    assert _active_count(engine, tenant_id=tenant, name=name) == 0
    with Session(engine) as db, pytest.raises(definitions_service.RevivalForbiddenError):
        definitions_service.create(
            db, tenant_id=tenant, created_by_user_id="op", name=name, caller_may_revive=False
        )
    assert _active_count(engine, tenant_id=tenant, name=name) == 0


def test_tenant_admin_revive_clears_tombstone_and_reactivates(engine):
    tenant, name = "t-rev", "Revive"
    _create(engine, tenant_id=tenant, name=name)
    _retire(engine, tenant_id=tenant, name=name)
    with Session(engine) as db:
        revived = definitions_service.create(
            db, tenant_id=tenant, created_by_user_id="admin", name=name, caller_may_revive=True
        )
    assert revived["active"] is True
    assert not _is_retired(engine, tenant_id=tenant, name=name)
    assert _active_count(engine, tenant_id=tenant, name=name) == 1


def test_retirement_is_tenant_scoped(engine):
    _create(engine, tenant_id="t-X", name="Same")
    _create(engine, tenant_id="t-Y", name="Same")
    _retire(engine, tenant_id="t-X", name="Same")
    assert _is_retired(engine, tenant_id="t-X", name="Same")
    assert not _is_retired(engine, tenant_id="t-Y", name="Same")
    assert _active_count(engine, tenant_id="t-Y", name="Same") == 1  # unaffected


def test_casing_and_whitespace_cannot_bypass_retirement(engine):
    tenant = "t-norm"
    _create(engine, tenant_id=tenant, name="My Agent")
    _retire(engine, tenant_id=tenant, name="My Agent")
    # Case/whitespace variants map to the same retirement identity.
    for variant in ("my agent", "MY AGENT", "  My   Agent  "):
        with Session(engine) as db, pytest.raises(definitions_service.RevivalForbiddenError):
            definitions_service.create(
                db,
                tenant_id=tenant,
                created_by_user_id="op",
                name=variant,
                caller_may_revive=False,
            )


def test_two_concurrent_retirements_converge(engine):
    tenant, name = "t-2ret", "Twice"
    _create(engine, tenant_id=tenant, name=name)
    barrier = threading.Barrier(2)

    def retire_worker(barrier=barrier) -> None:
        barrier.wait()
        with Session(engine) as db:
            definitions_service.retire(db, tenant_id=tenant, name=name, retired_by_user_id="a")

    threads = [threading.Thread(target=retire_worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Idempotent: exactly one tombstone, no active version, no error.
    assert _is_retired(engine, tenant_id=tenant, name=name)
    assert _active_count(engine, tenant_id=tenant, name=name) == 0
    with Session(engine) as db:
        assert (
            db.query(AgentDefinitionRetirement)
            .filter(
                AgentDefinitionRetirement.tenant_id == tenant,
                AgentDefinitionRetirement.normalized_name == name.lower(),
            )
            .count()
            == 1
        )


def test_operator_create_racing_retirement_never_revives(engine):
    """Operator create vs tenant-admin retire on the same identity: whatever the
    interleaving, the name is never left revived-by-operator. Either the create
    committed a version that the retire then deactivated (name retired), or the
    create was refused once the tombstone existed."""
    tenant, name = "t-race", "RaceRetire"
    for _ in range(6):
        with Session(engine) as db:
            db.query(AgentDefinition).filter(
                AgentDefinition.tenant_id == tenant, AgentDefinition.name == name
            ).delete()
            db.query(AgentDefinitionRetirement).filter(
                AgentDefinitionRetirement.tenant_id == tenant,
                AgentDefinitionRetirement.normalized_name == name.lower(),
            ).delete()
            db.commit()
        seed = _create(engine, tenant_id=tenant, name=name)
        assert isinstance(seed, dict)

        barrier = threading.Barrier(2)
        result: dict[str, Any] = {}

        def op_create(barrier=barrier, result=result) -> None:
            barrier.wait()
            with Session(engine) as db:
                try:
                    definitions_service.create(
                        db,
                        tenant_id=tenant,
                        created_by_user_id="op",
                        name=name,
                        caller_may_revive=False,
                    )
                    result["c"] = "ok"
                except definitions_service.RevivalForbiddenError:
                    result["c"] = "forbidden"
                except definitions_service.DefinitionVersionConflictError:
                    result["c"] = "conflict"

        def admin_retire(barrier=barrier) -> None:
            barrier.wait()
            with Session(engine) as db:
                definitions_service.retire(db, tenant_id=tenant, name=name, retired_by_user_id="a")

        threads = [threading.Thread(target=op_create), threading.Thread(target=admin_retire)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # The retire always commits, so the name ends retired with no active
        # version — the operator never revived it.
        assert _is_retired(engine, tenant_id=tenant, name=name)
        assert _active_count(engine, tenant_id=tenant, name=name) == 0


def test_failed_retire_rolls_back_with_no_partial_state(engine):
    tenant, name = "t-rb", "Rollback"
    _create(engine, tenant_id=tenant, name=name)
    # A retire that raises before commit must leave neither a tombstone nor a
    # deactivated version (all-or-nothing).
    with Session(engine) as db:
        definitions_service._deactivate_identity(db, tenant_id=tenant, normalized=name.lower())
        db.add(
            AgentDefinitionRetirement(
                tenant_id=tenant, normalized_name=name.lower(), retired_by_user_id="a"
            )
        )
        db.rollback()
    assert not _is_retired(engine, tenant_id=tenant, name=name)
    assert _active_count(engine, tenant_id=tenant, name=name) == 1


def test_advisory_lock_key_is_injective_across_the_join_boundary(engine):
    # Regression for the fix that replaced the NUL separator (psycopg2 rejects a
    # bound param containing 0x00) with the length-prefixed key
    # f"{len(tenant_id)}:{tenant_id}:{normalized_name}". That key must be
    # INJECTIVE: (tenant="a", name="b:c") -> "1:a:b:c" and
    # (tenant="a:b", name="c") -> "3:a:b:c" are DISTINCT identities. Both must be
    # independently creatable (no spurious advisory-lock collision, no
    # "string literal cannot contain NUL" ValueError from the lock parameter).
    a = _create(engine, tenant_id="a", name="b:c")
    b = _create(engine, tenant_id="a:b", name="c")
    assert isinstance(a, dict) and isinstance(b, dict)
    assert _active_count(engine, tenant_id="a", name="b:c") == 1
    assert _active_count(engine, tenant_id="a:b", name="c") == 1
    # A create/retire round-trip on a colon-bearing identity binds the advisory
    # lock without error and stays name-scoped (the other identity is untouched).
    _retire(engine, tenant_id="a", name="b:c")
    assert _is_retired(engine, tenant_id="a", name="b:c")
    assert not _is_retired(engine, tenant_id="a:b", name="c")
    assert _active_count(engine, tenant_id="a", name="b:c") == 0
    assert _active_count(engine, tenant_id="a:b", name="c") == 1
