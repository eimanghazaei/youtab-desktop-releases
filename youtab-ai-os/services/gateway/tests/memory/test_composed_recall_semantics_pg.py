"""Composed recall semantics: ownership, erasure and supersession (ADR-0043 on #362).

This is the *composition* proof for stacking supersession (ADR-0043) on the
erasure/tombstone substrate of #362. With both substrates on one migrated
PostgreSQL schema, a single recall query conjoins three independent exclusions
inside one ``WHERE`` clause, evaluated **before** ``ORDER BY`` / ``LIMIT``:

* ownership — ``user_scope_predicate`` (ND-09): another user's rows never enter
  the pool;
* erasure — ``recallable`` (#362 tombstone): a forgotten row is gone from recall;
* supersession — ``not_superseded`` (ADR-0043): a superseded claim is excluded
  while it and its edge remain durable history.

Every exclusion is paired with a positive control, so a change that made recall
return nothing would fail the control rather than pass an exclusion vacuously.
The before-``LIMIT`` guarantee is proven behaviourally: the excluded rows are the
most recent by ``occurred_at``, so a ``LIMIT 1`` recall can only return the right
older row if the predicates ran before the truncation, not after it.

Requires PostgreSQL: SQLite cannot run the PL/pgSQL append-only trigger and
renders the ``NOT EXISTS`` correlation differently. Bootstrap the schema first
(``scripts/ops/bootstrap_schema.py``); the module fixture then installs the
supersession table and its append-only trigger from the migration's own DDL, the
same way ``test_memory_supersession_pg.py`` does.
"""

from __future__ import annotations

import importlib.util
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from app.db.database import SessionLocal, engine
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.contradiction import ClaimRef, SupersessionManager, detect
from app.memory.contradiction.models import MemorySupersession
from app.memory.contradiction.recall import not_superseded
from app.memory.contradiction.types import Claim
from app.memory.models import MemoryEpisodic
from app.memory.store import MemoryStore, user_scope_predicate
from app.memory.tombstone import STATE_FORGOTTEN, recallable
from app.memory.types import (
    EventSource,
    MemoryEvent,
    MemoryKind,
    MemoryRef,
    MemoryScope,
    RedactionState,
)
from sqlalchemy import select, text
from sqlalchemy.dialects import postgresql

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql",
    reason="composed-recall proofs require real PostgreSQL; set DATABASE_URL",
)

_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0084_memory_supersession.py"
)


def _load_migration():
    spec = importlib.util.spec_from_file_location("m0073_composed_under_test", _MIGRATION_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module", autouse=True)
def _supersession_schema() -> Iterator[None]:
    """Install the supersession table + append-only trigger from the migration DDL."""
    migration = _load_migration()
    MemorySupersession.__table__.create(bind=engine, checkfirst=True)
    with engine.begin() as conn:
        conn.execute(text(migration._CREATE_FUNCTION_SQL))
        conn.execute(text(migration._DROP_TRIGGER_SQL))
        conn.execute(text(migration._CREATE_TRIGGER_SQL))
    yield


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass
class World:
    tenant: str
    user: str
    other: str
    store: MemoryStore
    manager: SupersessionManager


@pytest.fixture
def world() -> World:
    run = uuid.uuid4().hex[:12]
    return World(
        tenant=f"tnt_{run}",
        user=f"usr_{run}",
        other=f"usr_{run}_other",
        store=MemoryStore(),
        manager=SupersessionManager(),
    )


def _remember(
    store: MemoryStore, *, tenant: str, user: str, content: str, minutes_ago: float
) -> str:
    ref = store.insert_episodic(
        event=MemoryEvent(
            scope=MemoryScope(tenant_id=tenant, user_id=user, agent_id=None),
            authority=personal_write_authority(
                tenant_id=tenant,
                user_id=user,
                agent_id=None,
                operation=MemoryOperation.WRITE,
                purpose=MemoryPurpose.CONSOLIDATION,
                consent_basis=MemoryConsentBasis.GOVERNED_MAINTENANCE,
                retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
                source_surface="composed-recall-test-seed",
                correlation_id=f"composed-recall:{uuid.uuid4()}",
            ),
            kind=MemoryKind.EPISODIC,
            source=EventSource.OBSERVATION,
            content=content,
            occurred_at=_now() - timedelta(minutes=minutes_ago),
        ),
        embedding=None,
        importance=0.5,
        redacted_content=content,
        redaction_state=RedactionState.NONE,
        pii_flags=[],
    )
    return str(ref.id)


def _erase(store: MemoryStore, *, tenant: str, user: str, mem_id: str) -> None:
    store.erase(
        MemoryRef(id=uuid.UUID(mem_id), kind=MemoryKind.EPISODIC, tenant_id=tenant),
        reason="user erasure request",
        authority=personal_write_authority(
            tenant_id=tenant,
            user_id=user,
            agent_id=None,
            operation=MemoryOperation.DELETE,
            purpose=MemoryPurpose.LIFECYCLE,
            consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
            retention_class=MemoryRetentionClass.USER_MANAGED,
            source_surface="composed-recall-lifecycle-test",
            correlation_id=f"req:{mem_id}",
        ),
    )


def _recall_ids(store: MemoryStore, *, tenant: str, user: str, limit: int = 100) -> list[str]:
    rows = store.fetch_episodic_candidates(
        tenant_id=tenant,
        user_id=user,
        time_window_start=None,
        time_window_end=None,
        agent_id=None,
        limit=limit,
    )
    return [str(r.id) for r in rows]


def _ref(mem_id: str, *, tenant: str, user: str) -> ClaimRef:
    return ClaimRef(id=mem_id, kind="episodic", tenant_id=tenant, user_id=user)


# --------------------------------------------------------------------------- composition core


def test_recall_conjoins_ownership_erasure_and_supersession_before_limit(world: World):
    """One WHERE conjoins ownership + erasure + supersession, ahead of ORDER BY/LIMIT."""
    t, u, other = world.tenant, world.user, world.other

    # Owner scope U: one live row, a superseded pair, and a forgotten row.
    m_live = _remember(world.store, tenant=t, user=u, content="U live fact", minutes_ago=20)
    m_super_old = _remember(world.store, tenant=t, user=u, content="U corrected", minutes_ago=15)
    m_super_new = _remember(world.store, tenant=t, user=u, content="U stale", minutes_ago=1)
    m_forgotten = _remember(world.store, tenant=t, user=u, content="U secret", minutes_ago=2)
    # Another user's most-recent row — pure ownership control.
    m_other = _remember(world.store, tenant=t, user=other, content="B fact", minutes_ago=0.5)

    # Correct the (deliberately most-recent) stale row; erase the secret.
    world.manager.supersede(
        superseded=_ref(m_super_new, tenant=t, user=u),
        superseding=_ref(m_super_old, tenant=t, user=u),
        confidence=0.9,
    )
    _erase(world.store, tenant=t, user=world.user, mem_id=m_forgotten)

    ids = _recall_ids(world.store, tenant=t, user=u)
    # Positive controls: the live and the current (superseding) claim are recalled.
    assert m_live in ids, "positive control: a live owned memory must be recalled"
    assert m_super_old in ids, "positive control: the current (superseding) claim is recalled"
    # Negative controls, one per composed dimension.
    assert m_super_new not in ids, "supersession: the superseded claim is excluded"
    assert m_forgotten not in ids, "erasure: the forgotten claim is excluded"
    assert m_other not in ids, "ownership: another user's row is excluded"
    assert set(ids) == {m_live, m_super_old}

    # Before-LIMIT proof. The three excluded rows are the three most recent by
    # occurred_at (other@0.5m, superseded@1m, forgotten@2m). A LIMIT-1 recall can
    # only return m_super_old (15m) if all three predicates ran *before* the
    # truncation; had they run after a raw LIMIT 1, the row taken would have been
    # an excluded one and recall would be empty.
    top1 = _recall_ids(world.store, tenant=t, user=u, limit=1)
    assert top1 == [m_super_old], f"predicates must run before LIMIT; got {top1}"

    # Retention: every row still exists in the table unscoped — exclusions are
    # reads, not deletions. The forgotten row survives as a tombstoned shell.
    with SessionLocal() as db:
        present = {
            r.id for r in db.query(MemoryEpisodic).filter(MemoryEpisodic.tenant_id == t).all()
        }
    assert {m_live, m_super_old, m_super_new, m_forgotten, m_other} <= present

    # The exact predicate helpers store.py composes render as one WHERE that
    # conjoins all three exclusions and precedes LIMIT in the compiled SQL.
    stmt = (
        select(MemoryEpisodic)
        .where(
            MemoryEpisodic.tenant_id == t,
            user_scope_predicate(MemoryEpisodic, u),
            recallable(MemoryEpisodic),
            not_superseded(MemoryEpisodic),
        )
        .order_by(MemoryEpisodic.occurred_at.desc())
        .limit(1)
    )
    sql = str(stmt.compile(dialect=postgresql.dialect()))
    assert sql.index("WHERE") < sql.rindex("LIMIT"), "WHERE must precede LIMIT"
    assert "memory_lifecycle_state" in sql, "erasure predicate present"
    assert "memory_supersession" in sql and "NOT (EXISTS" in sql, "supersession predicate present"
    assert "user_id" in sql, "ownership predicate present"


def test_forgotten_and_superseded_are_not_resurrected(world: World):
    """Neither erasure nor supersession is walked back by later reads or a restart."""
    t, u = world.tenant, world.user
    forgotten = _remember(world.store, tenant=t, user=u, content="destroy me", minutes_ago=10)
    old = _remember(world.store, tenant=t, user=u, content="v1", minutes_ago=8)
    new = _remember(world.store, tenant=t, user=u, content="v2", minutes_ago=1)

    _erase(world.store, tenant=t, user=world.user, mem_id=forgotten)
    world.manager.supersede(
        superseded=_ref(old, tenant=t, user=u),
        superseding=_ref(new, tenant=t, user=u),
        confidence=0.9,
    )

    # Repeated recall cycles never resurrect either excluded row.
    for _ in range(3):
        ids = _recall_ids(world.store, tenant=t, user=u)
        assert forgotten not in ids and old not in ids
        assert new in ids

    # Across a simulated restart / engine replacement the exclusions hold, and
    # the durable facts are distinct: the forgotten row's content is destroyed,
    # the superseded row's content is retained (correction != deletion).
    engine.dispose()
    fresh = MemoryStore()
    ids = _recall_ids(fresh, tenant=t, user=u)
    assert forgotten not in ids and old not in ids and new in ids
    with SessionLocal() as db:
        gone = db.get(MemoryEpisodic, forgotten)
        kept = db.get(MemoryEpisodic, old)
    assert gone is not None and gone.memory_lifecycle_state == STATE_FORGOTTEN
    assert gone.content == "", "erasure destroys content"
    assert kept is not None and kept.content == "v1", "supersession retains content"


def test_contradiction_to_supersession_is_deterministic(world: World):
    """Detection is a stable function of stored claims; applying it supersedes deterministically."""
    t, u = world.tenant, world.user
    older = _remember(world.store, tenant=t, user=u, content="home city is Berlin", minutes_ago=10)
    newer = _remember(world.store, tenant=t, user=u, content="home city is Munich", minutes_ago=1)

    def _claim(cid: str, value: str, minutes_ago: float) -> Claim:
        return Claim(
            id=cid,
            kind="episodic",
            tenant_id=t,
            user_id=u,
            subject="home city",
            value=value,
            occurred_at=_now() - timedelta(minutes=minutes_ago),
        )

    a, b = _claim(older, "Berlin", 10), _claim(newer, "Munich", 1)
    v1 = detect(b, a)
    v2 = detect(b, a)
    # Same inputs -> byte-identical verdict (frozen dataclass equality).
    assert v1 == v2
    assert v1.should_supersede
    assert v1.superseded_id == older and v1.superseding_id == newer

    world.manager.apply_verdict(
        v1,
        superseded=_ref(older, tenant=t, user=u),
        superseding=_ref(newer, tenant=t, user=u),
    )
    ids = _recall_ids(world.store, tenant=t, user=u)
    assert ids == [newer], "the deterministic correction leaves only the current claim recallable"


def test_supersession_migration_up_down_reup_on_real_pg():
    """Reversibility on real PostgreSQL: upgrade, downgrade, and upgrade again all clean."""
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    migration = _load_migration()
    conn = engine.connect()
    trans = conn.begin()
    try:

        def _table_present() -> bool:
            return bool(
                conn.execute(text("SELECT to_regclass('public.memory_supersession')")).scalar()
            )

        def _trigger_present() -> bool:
            return (
                conn.execute(
                    text(
                        "SELECT tgname FROM pg_trigger WHERE "
                        "tgname = 'trg_memory_supersession_append_only'"
                    )
                ).first()
                is not None
            )

        # Clean slate inside the rolled-back transaction.
        conn.execute(text("DROP TABLE IF EXISTS memory_supersession CASCADE"))
        conn.execute(text("DROP FUNCTION IF EXISTS memory_supersession_append_only() CASCADE"))

        # up
        migration.op = Operations(MigrationContext.configure(conn))
        migration.upgrade()
        assert _table_present() and _trigger_present(), "upgrade builds table + trigger"

        # down
        migration.op = Operations(MigrationContext.configure(conn))
        migration.downgrade()
        assert not _table_present(), "downgrade removes the table"
        assert not _trigger_present(), "downgrade removes the trigger"

        # re-up: the migration is idempotently reversible, not one-shot.
        migration.op = Operations(MigrationContext.configure(conn))
        migration.upgrade()
        assert _table_present() and _trigger_present(), "re-upgrade rebuilds table + trigger"

        # The rebuilt trigger still refuses a delete (the guard travelled with it).
        conn.execute(
            text(
                "INSERT INTO memory_supersession (id, tenant_id, superseded_kind, superseded_id, "
                "superseding_kind, superseding_id, confidence, edge_kind, edge_kind_version, "
                "status, provenance) VALUES (:id, 't', 'episodic', 'x', 'episodic', 'y', 0.9, "
                "'supersedes', 1, 'active', '{}')"
            ),
            {"id": str(uuid.uuid4())},
        )
        with pytest.raises(Exception) as excinfo, conn.begin_nested():
            conn.execute(text("DELETE FROM memory_supersession"))
        assert "append-only" in str(excinfo.value)
    finally:
        trans.rollback()
        conn.close()
