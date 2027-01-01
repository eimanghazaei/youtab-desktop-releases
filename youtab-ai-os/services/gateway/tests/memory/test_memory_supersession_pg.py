"""Real-PostgreSQL proofs for memory supersession (ADR-0043).

Every test here runs real SQL against the configured database through the
production recall helpers and the supersession manager. A recording-session stub
could not prove any of it: the whole point is that the ``WHERE`` clause is right,
that the append-only trigger fires, and that a correction commits atomically with
its audit.

The suite refuses to pass by accident. Each exclusion assertion is paired with a
positive control — the superseding claim *is* returned, and an unscoped read
still sees every row — so a change that made recall return nothing would fail the
control rather than pass the exclusion vacuously.

Requires PostgreSQL. SQLite cannot run the PL/pgSQL append-only trigger and
renders ``NOT EXISTS`` correlation differently, so the file skips rather than
prove less. Bootstrap the schema first (``scripts/ops/bootstrap_schema.py``); the
module fixture then installs the supersession table and its append-only trigger
from the migration's own DDL.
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
from app.memory.contradiction import (
    ClaimRef,
    CrossScopeSupersessionError,
    HeldForReviewError,
    SupersessionManager,
    detect,
)
from app.memory.contradiction.models import IX_SUPERSEDED, MemorySupersession
from app.memory.contradiction.types import (
    EDGE_KIND_SUPERSEDES,
    EDGE_STATUS_ACTIVE,
    EDGE_STATUS_REVERSED,
    Claim,
)
from app.memory.models import MemoryAudit, MemoryEpisodic
from app.memory.store import MemoryStore
from app.memory.types import (
    EventSource,
    MemoryEvent,
    MemoryKind,
    MemoryScope,
    RedactionState,
)
from sqlalchemy import text

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql",
    reason="supersession proofs require real PostgreSQL; set DATABASE_URL",
)

_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0084_memory_supersession.py"
)


def _load_migration():
    spec = importlib.util.spec_from_file_location("m0073_under_test", _MIGRATION_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module", autouse=True)
def _supersession_schema() -> Iterator[None]:
    """Ensure the supersession table + append-only trigger exist.

    The table itself is a registered model, so ``bootstrap_schema.py`` builds it
    with ``create_all``; the append-only trigger is DDL only a migration installs,
    so the fixture applies it here from the migration's own SQL constants — one
    source of truth shared with ``test_migration_0073_upgrade_and_downgrade``.
    """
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
    """One isolated owner scope per test: a unique tenant nobody else touches."""

    tenant: str
    user: str
    store: MemoryStore
    manager: SupersessionManager


@pytest.fixture
def world() -> World:
    run = uuid.uuid4().hex[:12]
    return World(
        tenant=f"tnt_{run}",
        user=f"usr_{run}",
        store=MemoryStore(),
        manager=SupersessionManager(),
    )


# --------------------------------------------------------------------------- helpers


def _remember(
    store: MemoryStore,
    *,
    tenant: str,
    user: str,
    content: str,
    minutes_ago: int = 0,
    agent: str | None = None,
) -> str:
    ref = store.insert_episodic(
        event=MemoryEvent(
            scope=MemoryScope(tenant_id=tenant, user_id=user, agent_id=agent),
            authority=personal_write_authority(
                tenant_id=tenant,
                user_id=user,
                agent_id=agent,
                operation=MemoryOperation.WRITE,
                purpose=MemoryPurpose.CONSOLIDATION,
                consent_basis=MemoryConsentBasis.GOVERNED_MAINTENANCE,
                retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
                source_surface="supersession-test-seed",
                correlation_id=f"supersession:{uuid.uuid4()}",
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


def _reflect(store: MemoryStore, *, tenant: str, user: str, insight: str) -> str:
    source_id = _remember(
        store,
        tenant=tenant,
        user=user,
        content=f"authorized source for reflection: {insight}",
    )
    ref = store.insert_reflection(
        tenant_id=tenant,
        user_id=user,
        agent_id=None,
        question="what is true?",
        insight=insight,
        source_ids=[source_id],
        embedding=None,
        horizon_hours=168,
        authority=personal_write_authority(
            tenant_id=tenant,
            user_id=user,
            agent_id=None,
            operation=MemoryOperation.REFLECT,
            purpose=MemoryPurpose.REFLECTION,
            consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
            retention_class=MemoryRetentionClass.USER_MANAGED,
            source_surface="supersession-test-reflection",
            correlation_id=f"supersession-reflection:{uuid.uuid4()}",
        ),
    )
    return str(ref.id)


def _recall_episodic_ids(store: MemoryStore, *, tenant: str, user: str) -> list[str]:
    rows = store.fetch_episodic_candidates(
        tenant_id=tenant,
        user_id=user,
        time_window_start=None,
        time_window_end=None,
        agent_id=None,
        limit=100,
    )
    return [str(r.id) for r in rows]


def _recall_reflection_ids(store: MemoryStore, *, tenant: str, user: str) -> list[str]:
    rows = store.fetch_reflection_candidates(
        tenant_id=tenant, user_id=user, agent_id=None, limit=100
    )
    return [str(r.id) for r in rows]


def _ref(
    mem_id: str, *, tenant: str, user: str, kind: str = "episodic", workspace: str | None = None
) -> ClaimRef:
    return ClaimRef(id=mem_id, kind=kind, tenant_id=tenant, user_id=user, workspace_id=workspace)


# --------------------------------------------------------------------------- ND-01 / recall exclusion


def test_superseded_is_excluded_from_recall_superseding_is_returned(world: World):
    """Load-bearing: recall returns the current claim, excludes the superseded one."""
    old = _remember(
        world.store,
        tenant=world.tenant,
        user=world.user,
        content="home city is Berlin",
        minutes_ago=10,
    )
    new = _remember(
        world.store,
        tenant=world.tenant,
        user=world.user,
        content="home city is Munich",
        minutes_ago=1,
    )

    # Positive control: before any correction, both are recallable.
    assert set(_recall_episodic_ids(world.store, tenant=world.tenant, user=world.user)) == {
        old,
        new,
    }

    world.manager.supersede(
        superseded=_ref(old, tenant=world.tenant, user=world.user),
        superseding=_ref(new, tenant=world.tenant, user=world.user),
        confidence=0.9,
    )

    ids = _recall_episodic_ids(world.store, tenant=world.tenant, user=world.user)
    assert new in ids, "positive control: the superseding claim must still be recalled"
    assert old not in ids, "negative control: the superseded claim must be excluded"


def test_superseded_reflection_is_excluded_from_recall(world: World):
    old = _reflect(
        world.store, tenant=world.tenant, user=world.user, insight="the deploy window is Friday"
    )
    new = _reflect(
        world.store, tenant=world.tenant, user=world.user, insight="the deploy window is Monday"
    )
    assert set(_recall_reflection_ids(world.store, tenant=world.tenant, user=world.user)) == {
        old,
        new,
    }

    world.manager.supersede(
        superseded=_ref(old, tenant=world.tenant, user=world.user, kind="reflective"),
        superseding=_ref(new, tenant=world.tenant, user=world.user, kind="reflective"),
        confidence=0.8,
    )

    ids = _recall_reflection_ids(world.store, tenant=world.tenant, user=world.user)
    assert new in ids and old not in ids


# --------------------------------------------------------------------------- retention (correction != deletion)


def test_superseded_history_is_retained_not_deleted(world: World):
    """The superseded claim row and its edge survive; only recall drops it."""
    old = _remember(
        world.store, tenant=world.tenant, user=world.user, content="salary is 100k", minutes_ago=10
    )
    new = _remember(
        world.store, tenant=world.tenant, user=world.user, content="salary is 120k", minutes_ago=1
    )
    edge_id = world.manager.supersede(
        superseded=_ref(old, tenant=world.tenant, user=world.user),
        superseding=_ref(new, tenant=world.tenant, user=world.user),
        confidence=0.95,
    )

    # The superseded row itself is untouched — content intact, not blanked.
    with SessionLocal() as db:
        row = db.get(MemoryEpisodic, old)
        assert row is not None, "supersession must not delete the superseded claim"
        assert (
            row.content == "salary is 100k"
        ), "supersession must not blank content (that is erasure)"

    # The correction is auditable through the explicit history path.
    edges = world.manager.history(memory_id=old, tenant_id=world.tenant)
    assert [e.id for e in edges] == [edge_id]
    assert edges[0].superseding_id == new
    assert edges[0].confidence == 0.95
    assert edges[0].edge_kind == EDGE_KIND_SUPERSEDES

    # An audit row records the correction (evidence written with the edge).
    with SessionLocal() as db:
        audits = (
            db.query(MemoryAudit)
            .filter(MemoryAudit.tenant_id == world.tenant, MemoryAudit.action == "supersede")
            .all()
        )
        assert len(audits) == 1 and audits[0].target_id == old


# --------------------------------------------------------------------------- ND-06 durability across restart


def test_correction_survives_a_simulated_restart(world: World):
    old = _remember(
        world.store, tenant=world.tenant, user=world.user, content="prefers tea", minutes_ago=10
    )
    new = _remember(
        world.store, tenant=world.tenant, user=world.user, content="prefers coffee", minutes_ago=1
    )
    world.manager.supersede(
        superseded=_ref(old, tenant=world.tenant, user=world.user),
        superseding=_ref(new, tenant=world.tenant, user=world.user),
        confidence=0.9,
    )

    # Simulate a restart / engine replacement: drop every pooled connection and
    # build fresh store objects. The correction lives only in PostgreSQL now.
    engine.dispose()
    fresh_store = MemoryStore()
    fresh_manager = SupersessionManager()

    ids = _recall_episodic_ids(fresh_store, tenant=world.tenant, user=world.user)
    assert old not in ids and new in ids, "the correction must be honoured after a restart"
    assert fresh_manager.is_superseded(memory_id=old, tenant_id=world.tenant)


# --------------------------------------------------------------------------- ND-09 ownership composition


def test_supersession_composes_with_ownership_scope(world: World):
    """A's superseded fact never leaks to B; B's live fact returns; A sees current."""
    user_a = world.user
    user_b = f"{world.user}_b"

    a_old = _remember(
        world.store, tenant=world.tenant, user=user_a, content="A: role is engineer", minutes_ago=10
    )
    a_new = _remember(
        world.store, tenant=world.tenant, user=user_a, content="A: role is manager", minutes_ago=1
    )
    b_live = _remember(
        world.store, tenant=world.tenant, user=user_b, content="B: role is designer", minutes_ago=5
    )

    world.manager.supersede(
        superseded=_ref(a_old, tenant=world.tenant, user=user_a),
        superseding=_ref(a_new, tenant=world.tenant, user=user_a),
        confidence=0.9,
    )

    a_ids = _recall_episodic_ids(world.store, tenant=world.tenant, user=user_a)
    b_ids = _recall_episodic_ids(world.store, tenant=world.tenant, user=user_b)

    # A: supersession honoured within A's own scope.
    assert a_new in a_ids and a_old not in a_ids
    # B: sees only B's live fact — neither of A's rows, superseded or current.
    assert b_ids == [b_live]
    assert a_old not in b_ids and a_new not in b_ids

    # Positive control: all three rows still exist unscoped — exclusions aren't vacuous.
    with SessionLocal() as db:
        present = {
            r.id
            for r in db.query(MemoryEpisodic).filter(MemoryEpisodic.tenant_id == world.tenant).all()
        }
    assert {a_old, a_new, b_live} <= present


def test_cross_owner_supersession_is_refused(world: World):
    """A claim in one user's scope can never supersede another user's (ND-09)."""
    a = _remember(
        world.store, tenant=world.tenant, user=world.user, content="A fact", minutes_ago=5
    )
    other_user = f"{world.user}_other"
    b = _remember(
        world.store, tenant=world.tenant, user=other_user, content="B fact", minutes_ago=1
    )

    with pytest.raises(CrossScopeSupersessionError):
        world.manager.supersede(
            superseded=_ref(a, tenant=world.tenant, user=world.user),
            superseding=_ref(b, tenant=world.tenant, user=other_user),
            confidence=0.9,
        )
    # No edge was written — the refusal is before any mutation.
    with SessionLocal() as db:
        assert (
            db.query(MemorySupersession)
            .filter(MemorySupersession.tenant_id == world.tenant)
            .count()
            == 0
        )


def test_cross_tenant_and_cross_workspace_supersession_is_refused(world: World):
    a = _remember(
        world.store, tenant=world.tenant, user=world.user, content="A fact", minutes_ago=5
    )
    # Cross-tenant.
    with pytest.raises(CrossScopeSupersessionError):
        world.manager.supersede(
            superseded=_ref(a, tenant=world.tenant, user=world.user),
            superseding=ClaimRef(
                id=str(uuid.uuid4()), kind="episodic", tenant_id="other_tenant", user_id=world.user
            ),
            confidence=0.9,
        )
    # Cross-workspace within one tenant/user.
    with pytest.raises(CrossScopeSupersessionError):
        world.manager.supersede(
            superseded=_ref(a, tenant=world.tenant, user=world.user, workspace="ws1"),
            superseding=ClaimRef(
                id=str(uuid.uuid4()),
                kind="episodic",
                tenant_id=world.tenant,
                user_id=world.user,
                workspace_id="ws2",
            ),
            confidence=0.9,
        )


# --------------------------------------------------------------------------- append-only control (negative)


def test_append_only_trigger_refuses_delete_of_an_edge(world: World):
    old = _remember(world.store, tenant=world.tenant, user=world.user, content="x", minutes_ago=5)
    new = _remember(world.store, tenant=world.tenant, user=world.user, content="y", minutes_ago=1)
    edge_id = world.manager.supersede(
        superseded=_ref(old, tenant=world.tenant, user=world.user),
        superseding=_ref(new, tenant=world.tenant, user=world.user),
        confidence=0.9,
    )
    with pytest.raises(Exception) as excinfo, engine.begin() as conn:
        conn.execute(text("DELETE FROM memory_supersession WHERE id = :i"), {"i": edge_id})
    assert "append-only" in str(excinfo.value)
    # The edge is retained despite the delete attempt.
    assert world.manager.is_superseded(memory_id=old, tenant_id=world.tenant)


def test_append_only_trigger_refuses_rewriting_the_confidence(world: World):
    old = _remember(world.store, tenant=world.tenant, user=world.user, content="x", minutes_ago=5)
    new = _remember(world.store, tenant=world.tenant, user=world.user, content="y", minutes_ago=1)
    edge_id = world.manager.supersede(
        superseded=_ref(old, tenant=world.tenant, user=world.user),
        superseding=_ref(new, tenant=world.tenant, user=world.user),
        confidence=0.9,
    )
    with pytest.raises(Exception) as excinfo, engine.begin() as conn:
        conn.execute(
            text("UPDATE memory_supersession SET confidence = 0.1 WHERE id = :i"),
            {"i": edge_id},
        )
    assert "immutable" in str(excinfo.value)


# --------------------------------------------------------------------------- ND-08 held / atomic audit


def test_low_confidence_verdict_is_held_and_not_applied(world: World):
    """A held verdict is refused by apply_verdict; no edge is written (ND-08)."""
    old = _remember(world.store, tenant=world.tenant, user=world.user, content="a", minutes_ago=5)
    new = _remember(world.store, tenant=world.tenant, user=world.user, content="b", minutes_ago=1)
    a = Claim(
        id=old,
        kind="episodic",
        tenant_id=world.tenant,
        user_id=world.user,
        subject="s one",
        value="a",
        embedding=(1.0, 0.0, 0.0),
        embedding_space="v1",
    )
    b = Claim(
        id=new,
        kind="episodic",
        tenant_id=world.tenant,
        user_id=world.user,
        subject="s two",
        value="b",
        embedding=(0.6, 0.8, 0.0),
        embedding_space="v1",
    )
    verdict = detect(b, a, subject_match_floor=0.5, confidence_floor=0.99)
    assert verdict.contradicts and verdict.held_for_review

    with pytest.raises(HeldForReviewError):
        world.manager.apply_verdict(
            verdict,
            superseded=_ref(old, tenant=world.tenant, user=world.user),
            superseding=_ref(new, tenant=world.tenant, user=world.user),
        )
    # Held means both claims remain recallable — nothing was superseded.
    assert set(_recall_episodic_ids(world.store, tenant=world.tenant, user=world.user)) == {
        old,
        new,
    }


def test_failed_audit_aborts_the_whole_correction(world: World, monkeypatch: pytest.MonkeyPatch):
    """Evidence and mutation share one transaction: no audit -> no edge (ND-08)."""
    old = _remember(world.store, tenant=world.tenant, user=world.user, content="a", minutes_ago=5)
    new = _remember(world.store, tenant=world.tenant, user=world.user, content="b", minutes_ago=1)

    def _boom(*args, **kwargs):
        raise RuntimeError("audit sink unavailable")

    monkeypatch.setattr(SupersessionManager, "_write_audit", staticmethod(_boom))

    with pytest.raises(RuntimeError, match="audit sink unavailable"):
        world.manager.supersede(
            superseded=_ref(old, tenant=world.tenant, user=world.user),
            superseding=_ref(new, tenant=world.tenant, user=world.user),
            confidence=0.9,
        )

    # The edge insert was rolled back with the failed audit — no partial edge.
    with SessionLocal() as db:
        assert (
            db.query(MemorySupersession)
            .filter(MemorySupersession.tenant_id == world.tenant)
            .count()
            == 0
        )
    # And recall is unaffected: both claims still there.
    assert set(_recall_episodic_ids(world.store, tenant=world.tenant, user=world.user)) == {
        old,
        new,
    }


# --------------------------------------------------------------------------- ND-12 reversibility


def test_reversal_restores_the_earlier_claim_and_retains_history(world: World):
    old = _remember(world.store, tenant=world.tenant, user=world.user, content="v1", minutes_ago=10)
    new = _remember(world.store, tenant=world.tenant, user=world.user, content="v2", minutes_ago=1)
    edge_id = world.manager.supersede(
        superseded=_ref(old, tenant=world.tenant, user=world.user),
        superseding=_ref(new, tenant=world.tenant, user=world.user),
        confidence=0.9,
    )
    # After correction: new is current, old excluded.
    assert set(_recall_episodic_ids(world.store, tenant=world.tenant, user=world.user)) == {new}

    world.manager.reverse(edge_id=edge_id, confidence=0.95)

    # After reversal: old is current again, new excluded.
    ids = _recall_episodic_ids(world.store, tenant=world.tenant, user=world.user)
    assert ids == [old], f"reversal must restore the earlier claim, got {ids}"

    # Full history retained: the original edge is kept as 'reversed', a new
    # edge is appended — nothing was deleted.
    with SessionLocal() as db:
        edges = (
            db.query(MemorySupersession).filter(MemorySupersession.tenant_id == world.tenant).all()
        )
    statuses = sorted(e.status for e in edges)
    assert statuses == [EDGE_STATUS_ACTIVE, EDGE_STATUS_REVERSED]
    original = next(e for e in edges if e.id == edge_id)
    assert original.status == EDGE_STATUS_REVERSED
    assert (
        original.confidence == 0.9
    ), "the reversed edge keeps its original confidence (retained history)"


# --------------------------------------------------------------------------- ND-03 / ND-11 / ND-10


def test_supersession_edge_is_deterministic_and_engine_neutral(world: World):
    """The stored edge is a function of its inputs only — stable across an engine swap (ND-03)."""
    old = _remember(world.store, tenant=world.tenant, user=world.user, content="a", minutes_ago=5)
    new = _remember(world.store, tenant=world.tenant, user=world.user, content="b", minutes_ago=1)
    edge_id = world.manager.supersede(
        superseded=_ref(old, tenant=world.tenant, user=world.user),
        superseding=_ref(new, tenant=world.tenant, user=world.user),
        confidence=0.9,
        edge_kind_version=2,  # ND-10: the edge kind is versioned and stored verbatim
    )
    with SessionLocal() as db:
        edge = db.get(MemorySupersession, edge_id)
    assert edge.superseded_id == old
    assert edge.superseding_id == new
    assert edge.confidence == 0.9
    assert edge.edge_kind == EDGE_KIND_SUPERSEDES
    assert edge.edge_kind_version == 2
    assert edge.status == EDGE_STATUS_ACTIVE


def test_recall_exclusion_index_exists_and_retention_is_preserved(world: World):
    """The exclusion probe is indexed (ND-11) and superseded rows are retained."""
    with engine.connect() as conn:
        idx = (
            conn.execute(
                text("SELECT indexname FROM pg_indexes WHERE tablename = 'memory_supersession'")
            )
            .scalars()
            .all()
        )
    assert IX_SUPERSEDED in idx

    old = _remember(world.store, tenant=world.tenant, user=world.user, content="a", minutes_ago=5)
    new = _remember(world.store, tenant=world.tenant, user=world.user, content="b", minutes_ago=1)
    world.manager.supersede(
        superseded=_ref(old, tenant=world.tenant, user=world.user),
        superseding=_ref(new, tenant=world.tenant, user=world.user),
        confidence=0.9,
    )
    # Retention: the count of stored episodic rows did not drop — the row is
    # excluded from recall, not removed from the table.
    with SessionLocal() as db:
        stored = db.query(MemoryEpisodic).filter(MemoryEpisodic.tenant_id == world.tenant).count()
    assert stored == 2


# --------------------------------------------------------------------------- migration proof


def test_migration_0073_upgrade_and_downgrade():
    """The real migration builds the table + trigger and cleanly tears them down.

    Runs in a transaction that is rolled back, so it neither depends on nor
    disturbs the module-level schema. Proves the append-only trigger the
    migration installs, and that downgrade drops the edge substrate while a
    seeded claim row survives (ND-12 downgrade half).
    """
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    migration = _load_migration()
    tenant = f"mig_{uuid.uuid4().hex[:8]}"
    conn = engine.connect()
    trans = conn.begin()
    try:
        # A claim row that must survive a downgrade of the supersession substrate.
        claim_id = str(uuid.uuid4())
        authority_id = f"legacy-test-{uuid.uuid4()}"
        conn.execute(
            text(
                "INSERT INTO memory_authority_decisions (id, tenant_id, user_id, operation, "
                "purpose, consent_basis, retention_class, source_surface, actor_id, "
                "correlation_id, policy_epoch, consent_epoch, decision) VALUES "
                "(:authority_id, :t, :u, 'write', 'legacy_unresolved', "
                "'legacy_unresolved', 'legacy_unresolved', 'legacy_test_seed', :u, :id, "
                "'legacy-unresolved', 0, 'legacy_unresolved')"
            ),
            {"authority_id": authority_id, "id": claim_id, "t": tenant, "u": "u"},
        )
        conn.execute(
            text(
                "INSERT INTO memory_episodic (id, tenant_id, user_id, authority_decision_id, "
                "source, content, "
                "occurred_at, importance, confidence, tags, entities, pii_flags, "
                "redaction_state, decay_floor, pinned, provenance, reflected_into, "
                "access_count, cognitive_category) VALUES (:id, :t, :u, :authority_id, "
                "'observation', 'keep me', now(), 0.5, 1.0, '[]', '[]', '[]', 'none', "
                "0.0, false, '{}', '[]', 0, 'episodic')"
            ),
            {"authority_id": authority_id, "id": claim_id, "t": tenant, "u": "u"},
        )

        # Clean slate for the substrate inside this transaction, then apply the
        # real migration through a programmatically-bound Operations context.
        conn.execute(text("DROP TABLE IF EXISTS memory_supersession CASCADE"))
        conn.execute(text("DROP FUNCTION IF EXISTS memory_supersession_append_only() CASCADE"))
        migration.op = Operations(MigrationContext.configure(conn))

        migration.upgrade()
        assert conn.execute(text("SELECT to_regclass('public.memory_supersession')")).scalar()
        trg = conn.execute(
            text(
                "SELECT tgname FROM pg_trigger WHERE tgname = 'trg_memory_supersession_append_only'"
            )
        ).first()
        assert trg is not None, "upgrade must install the append-only trigger"

        # The trigger the migration installed refuses a delete. The refusal
        # aborts its statement, so run it inside a SAVEPOINT and roll back to it
        # — the outer transaction (and the seeded claim) is left intact.
        conn.execute(
            text(
                "INSERT INTO memory_supersession (id, tenant_id, superseded_kind, superseded_id, "
                "superseding_kind, superseding_id, confidence, edge_kind, edge_kind_version, status, provenance) "
                "VALUES (:id, :t, 'episodic', 'x', 'episodic', 'y', 0.9, 'supersedes', 1, 'active', '{}')"
            ),
            {"id": str(uuid.uuid4()), "t": tenant},
        )
        with pytest.raises(Exception) as excinfo, conn.begin_nested():
            conn.execute(
                text("DELETE FROM memory_supersession WHERE tenant_id = :t"), {"t": tenant}
            )
        assert "append-only" in str(excinfo.value)

        migration.op = Operations(MigrationContext.configure(conn))
        migration.downgrade()
        assert (
            conn.execute(text("SELECT to_regclass('public.memory_supersession')")).scalar() is None
        )
        # The claim row survives the downgrade — downgrade removes the edge
        # substrate only, never a claim.
        survived = conn.execute(
            text("SELECT content FROM memory_episodic WHERE id = :id"), {"id": claim_id}
        ).scalar()
        assert survived == "keep me"
    finally:
        trans.rollback()
        conn.close()
