"""The enforcement migration is reversible on real PostgreSQL (ADR-0046 ND-12).

Migration ``0073`` is applied and reverted directly through a bound Alembic
``Operations`` context, so the proof does not depend on the revision graph
resolving. It sits in the CP-02 chain directly above ``0087_tool_acl_nullable_inherit``.
Upgrade creates the shared counter table and its constraints, a row round-trips
through it, downgrade drops it cleanly, and a second upgrade forward-recovers —
the reversible/forward-recoverable contract, end to end.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.orm import sessionmaker

from app.agents.shared_enforcement.counters import Outcome, try_consume

from .conftest import POSTGRES_ONLY

pytestmark = POSTGRES_ONLY

_TABLE = "shared_enforcement_counters"
_MIGRATION = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "0088_shared_durable_enforcement.py"
)


def _load_migration():
    spec = importlib.util.spec_from_file_location("mig_0073_test", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _apply(engine, migration_module, which: str) -> None:
    """Run ``upgrade``/``downgrade`` with ``op`` bound to a real connection."""
    with engine.begin() as conn:
        operations = Operations(MigrationContext.configure(conn))
        original = migration_module.op
        migration_module.op = operations
        try:
            getattr(migration_module, which)()
        finally:
            migration_module.op = original


def test_revision_lineage_is_declared():
    module = _load_migration()
    assert module.revision == "0088_shared_durable_enforcement"
    # Renumbered onto the live main head; the behavioural proof below does not
    # depend on the graph resolving.
    assert module.down_revision == "0087_tool_acl_nullable_inherit"


def test_upgrade_creates_downgrade_drops_and_upgrade_recovers(engine, sessions):
    module = _load_migration()

    # Start from a known-absent table so upgrade is what creates it.
    with engine.begin() as conn:
        conn.execute(sa.text(f"DROP TABLE IF EXISTS {_TABLE}"))
    assert not sa.inspect(engine).has_table(_TABLE)

    # Upgrade builds the table, its composite PK, the non-negative CHECK, and the
    # expiry index.
    _apply(engine, module, "upgrade")
    inspector = sa.inspect(engine)
    assert inspector.has_table(_TABLE)
    pk = inspector.get_pk_constraint(_TABLE)["constrained_columns"]
    assert pk == ["scope", "resource_key", "window_key"], pk
    checks = {c["name"] for c in inspector.get_check_constraints(_TABLE)}
    assert "ck_shared_enforcement_counters_nonneg" in checks
    indexes = {i["name"] for i in inspector.get_indexes(_TABLE)}
    assert "ix_shared_enforcement_counters_expiry" in indexes

    # A row round-trips through the freshly migrated table and enforces.
    session = sessions()
    assert (
        try_consume(session, scope="mig", resource_key="k", window_key="w", limit=1).outcome
        is Outcome.GRANTED
    )
    assert (
        try_consume(session, scope="mig", resource_key="k", window_key="w", limit=1).outcome
        is Outcome.LIMIT_EXCEEDED
    )
    session.commit()
    session.close()

    # Downgrade removes it cleanly.
    _apply(engine, module, "downgrade")
    assert not sa.inspect(engine).has_table(_TABLE)

    # Forward-recover: upgrade again restores an empty, enforcing table.
    _apply(engine, module, "upgrade")
    assert sa.inspect(engine).has_table(_TABLE)
    recovered = sessionmaker(bind=engine, future=True)()
    assert (
        try_consume(recovered, scope="mig2", resource_key="k", window_key="w", limit=2).outcome
        is Outcome.GRANTED
    )
    recovered.commit()
    recovered.close()
