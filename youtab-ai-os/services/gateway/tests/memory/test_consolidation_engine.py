"""ADR-0049 consolidation engine: consolidation, provenance, retrieval, learning.

Real PostgreSQL (idempotency, before-limit selection, provenance and crash
recovery are the invariants that only PostgreSQL proves); the hash embedding
fallback from the suite conftest keeps everything deterministic. Set
``DATABASE_URL`` to PostgreSQL; the suite skips otherwise.

Each test asserts one ADR-0049 non-degradation invariant (ND-01…ND-12); the
mapping is named in each test's docstring and collected in the PR report.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone

import pytest
from app.memory.authority import MEMORY_AUTHORITY_POLICY_EPOCH
from app.memory.config import get_memory_config
from app.memory.consolidation_engine.config import (
    STAGE_ARCHIVED,
    STAGE_CONSOLIDATING,
    STAGE_PROMOTED,
    get_consolidation_config,
    reset_consolidation_config,
)
from app.memory.consolidation_engine.jobs import (
    EPISODIC_TO_SEMANTIC,
    consolidate_episodic_to_semantic_in_session,
    consolidate_procedural_in_session,
    run_episodic_to_semantic,
)
from app.memory.consolidation_engine.models import (
    MemoryConsolidationCursor,
    MemoryConsolidationProvenance,
)
from app.memory.consolidation_engine.provenance import (
    CrossTenantProvenanceError,
    UnsupportedContractVersionError,
    assert_supported_version,
    current_stage,
    provenance_for,
    record_provenance_edge,
    record_stage_transition,
    source_ids_for,
    stage_history,
)
from app.memory.consolidation_engine.retrieval import (
    ChannelUnavailable,
    fuse_and_validate,
    hybrid_recall,
    vector_channel,
)
from app.memory.models import (
    MemoryAuthorityDecision,
    MemoryEpisodic,
    MemoryOutbox,
    MemoryProcedure,
    MemorySemantic,
)
from app.memory.outbox_drain import OutboxDrain
from app.memory.types import MemoryKind
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from tests.memory._fake_qdrant import FakeQdrant

TENANT = "tenant-consol"
USER = "user-consol"
BASE = datetime(2026, 8, 1, 12, 0, 0, tzinfo=timezone.utc)
NOW = BASE + timedelta(days=2)

_TRUNCATE = (
    "memory_episodic",
    "memory_reflective",
    "memory_semantic",
    "memory_entities",
    "memory_procedural",
    "memory_outbox",
    "memory_consolidation_provenance",
    "memory_consolidation_cursor",
    "memory_learning_stage",
    "memory_authority_decisions",
)


def _require_pg() -> str:
    url = os.environ.get("DATABASE_URL", "")
    if not url.startswith("postgres"):
        pytest.skip("consolidation engine tests require PostgreSQL via DATABASE_URL")
    return url


@pytest.fixture(scope="module")
def pg_engine():
    url = _require_pg()
    from app.db.model_registry import register_all_models

    register_all_models()
    from app.db.database import Base

    engine = create_engine(url, future=True)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def session_factory(pg_engine) -> Iterator[sessionmaker]:
    factory = sessionmaker(bind=pg_engine, expire_on_commit=False, future=True)
    with pg_engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {', '.join(_TRUNCATE)} RESTART IDENTITY CASCADE"))
    yield factory
    with pg_engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {', '.join(_TRUNCATE)} RESTART IDENTITY CASCADE"))


def _claim(subject: str = "Ada", predicate: str = "prefers", obj: str = "tea") -> dict:
    return {"subject": subject, "predicate": predicate, "object": obj}


def _episode(
    db: Session,
    *,
    content: str,
    claims: list[dict] | None = None,
    procedure: dict | None = None,
    occurred_at: datetime,
    importance: float = 0.5,
    user_id: str = USER,
    tenant_id: str = TENANT,
    embedding: list[float] | None = None,
) -> str:
    provenance: dict = {}
    if claims is not None:
        provenance["claims"] = claims
    if procedure is not None:
        provenance["procedure"] = procedure
    rid = uuid.uuid4().hex
    authority_decision_id = uuid.uuid4().hex
    db.add(
        MemoryAuthorityDecision(
            id=authority_decision_id,
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=None,
            operation="write",
            purpose="consolidation",
            consent_basis="governed_maintenance",
            retention_class="standard",
            source_surface="consolidation_test_seed",
            grant_reference=f"governed-maintenance:{authority_decision_id}",
            actor_id=user_id,
            correlation_id=rid,
            policy_epoch=MEMORY_AUTHORITY_POLICY_EPOCH,
            consent_epoch=1,
            decision="allow",
        )
    )
    db.add(
        MemoryEpisodic(
            id=rid,
            tenant_id=tenant_id,
            user_id=user_id,
            authority_decision_id=authority_decision_id,
            source="observation",
            content=content,
            occurred_at=occurred_at,
            importance=importance,
            confidence=1.0,
            embedding=embedding if embedding is not None else [0.1] * 64,
            # ADR-0052 (integration): a stored vector implies a non-null space id
            # (ck_memory_episodic_vector_has_space). This seed always carries an
            # embedding, so it must name a space; the value is irrelevant to the
            # consolidation logic under test.
            embedding_space_id="cp02-test-space",
            provenance=provenance,
        )
    )
    return rid


def _consolidate(session_factory, *, now: datetime = NOW, tenant_id: str = TENANT):
    return run_episodic_to_semantic(tenant_id=tenant_id, now=now, session_factory=session_factory)


def _facts(db: Session, tenant_id: str = TENANT) -> list[MemorySemantic]:
    return list(
        db.execute(select(MemorySemantic).where(MemorySemantic.tenant_id == tenant_id))
        .scalars()
        .all()
    )


# ---------------------------------------------------------------------------
# Consolidation core: promotion, provenance, confidence, temporal validity
# ---------------------------------------------------------------------------


def test_repeated_episodes_promote_to_semantic_with_provenance(session_factory):
    """Core + ND-06: a repeated, consistent claim is promoted and every source
    episode is recorded as durable provenance."""
    with session_factory() as db:
        e1 = _episode(db, content="Ada prefers tea", claims=[_claim()], occurred_at=BASE)
        e2 = _episode(
            db,
            content="again, Ada prefers tea",
            claims=[_claim()],
            occurred_at=BASE + timedelta(hours=1),
        )
        db.commit()

    report = _consolidate(session_factory)
    assert report.promoted == 1
    assert report.provenance_edges == 2

    with session_factory() as db:
        facts = _facts(db)
        assert len(facts) == 1
        fact = facts[0]
        assert fact.predicate == "prefers"
        assert fact.object_literal == "tea"
        edges = provenance_for(db, tenant_id=TENANT, target_kind="semantic", target_id=fact.id)
        assert {edge.source_id for edge in edges} == {e1, e2}
        assert all(edge.method == EPISODIC_TO_SEMANTIC for edge in edges)


def test_single_episode_does_not_promote(session_factory):
    """Core: one episode is not enough support; nothing is promoted."""
    with session_factory() as db:
        _episode(db, content="Ada prefers tea", claims=[_claim()], occurred_at=BASE)
        db.commit()

    report = _consolidate(session_factory)
    assert report.promoted == 0
    assert report.skipped_low_support == 1
    with session_factory() as db:
        assert _facts(db) == []
        assert db.execute(select(MemoryConsolidationProvenance)).scalars().all() == []


def test_semantic_fact_cites_its_sources(session_factory):
    """Core: the fact's ``sources`` and its provenance edges name the episodes."""
    with session_factory() as db:
        ids = {
            _episode(
                db, content=f"claim {i}", claims=[_claim()], occurred_at=BASE + timedelta(hours=i)
            )
            for i in range(3)
        }
        db.commit()

    _consolidate(session_factory)
    with session_factory() as db:
        fact = _facts(db)[0]
        assert set(fact.sources) == ids
        assert (
            set(source_ids_for(db, tenant_id=TENANT, target_kind="semantic", target_id=fact.id))
            == ids
        )


def test_confidence_grows_with_support_and_is_durable(session_factory):
    """Confidence + ND-05: confidence follows the configured curve 1 - base**support."""
    with session_factory() as db:
        for i in range(4):
            _episode(db, content=f"e{i}", claims=[_claim()], occurred_at=BASE + timedelta(hours=i))
        db.commit()

    _consolidate(session_factory)
    cfg = get_consolidation_config()
    expected = 1.0 - cfg.confidence_base**4  # 4 sources
    with session_factory() as db:
        fact = _facts(db)[0]
        assert fact.confidence == pytest.approx(expected)


def test_temporal_validity_is_recorded(session_factory):
    """Provenance/temporal: valid_from is the earliest source; valid_to open."""
    with session_factory() as db:
        _episode(db, content="early", claims=[_claim()], occurred_at=BASE)
        _episode(db, content="late", claims=[_claim()], occurred_at=BASE + timedelta(hours=5))
        db.commit()

    _consolidate(session_factory)
    with session_factory() as db:
        fact = _facts(db)[0]
        assert fact.valid_from.replace(tzinfo=timezone.utc) == BASE
        assert fact.valid_to is None


# ---------------------------------------------------------------------------
# ND-06 idempotency / ND-08 resumability
# ---------------------------------------------------------------------------


def test_consolidation_is_idempotent_over_a_window(session_factory):
    """ND-06: re-running over the same window creates no duplicate fact or edge."""
    with session_factory() as db:
        for i in range(2):
            _episode(db, content=f"e{i}", claims=[_claim()], occurred_at=BASE + timedelta(hours=i))
        db.commit()

    _consolidate(session_factory)
    # Force a re-run over the SAME window by resetting the cursor (a crash that
    # lost the advance would do the same).
    with session_factory() as db:
        db.execute(
            MemoryConsolidationCursor.__table__.delete().where(
                MemoryConsolidationCursor.tenant_id == TENANT
            )
        )
        db.commit()

    report2 = _consolidate(session_factory)
    assert report2.promoted == 0, "the fact already exists; no second promotion"
    assert report2.provenance_edges == 0, "edges already exist; the unique key dedups"
    with session_factory() as db:
        assert len(_facts(db)) == 1
        assert len(db.execute(select(MemoryConsolidationProvenance)).scalars().all()) == 2


def test_consolidation_is_resumable_after_a_crash(session_factory):
    """ND-06/ND-08: a crash before commit leaves resumable state (no cursor
    advance, no half-promotion); re-running completes cleanly."""
    with session_factory() as db:
        for i in range(2):
            _episode(db, content=f"e{i}", claims=[_claim()], occurred_at=BASE + timedelta(hours=i))
        db.commit()

    # Crash: run the core, then roll back instead of committing.
    with session_factory() as db:
        consolidate_episodic_to_semantic_in_session(db, tenant_id=TENANT, now=NOW)
        db.rollback()

    with session_factory() as db:
        assert _facts(db) == [], "nothing persisted from the crashed run"
        assert (
            db.execute(select(MemoryConsolidationCursor)).scalars().all() == []
        ), "cursor did not advance"

    # Resume: run again and commit.
    report = _consolidate(session_factory)
    assert report.promoted == 1
    with session_factory() as db:
        assert len(_facts(db)) == 1
        cursor = db.execute(select(MemoryConsolidationCursor)).scalar_one()
        assert cursor.window_end.replace(tzinfo=timezone.utc) == NOW


# ---------------------------------------------------------------------------
# ND-09 tenancy / scope
# ---------------------------------------------------------------------------


def test_provenance_never_crosses_a_tenant(session_factory):
    """ND-09: a provenance edge spanning two tenants is refused at the write."""
    with session_factory() as db:
        with pytest.raises(CrossTenantProvenanceError):
            record_provenance_edge(
                db,
                tenant_id=TENANT,
                target_kind="semantic",
                target_id="fact-1",
                source_kind="episodic",
                source_id="ep-other",
                method="x",
                confidence=0.5,
                source_tenant_id="tenant-OTHER",
                target_tenant_id=TENANT,
            )


def test_consolidation_is_tenant_scoped(session_factory):
    """ND-09: an identical claim in another tenant does not feed this tenant's
    fact, and no cross-tenant provenance edge is written."""
    with session_factory() as db:
        mine = [
            _episode(
                db, content="Ada prefers tea", claims=[_claim()], occurred_at=BASE, tenant_id=TENANT
            )
        ]
        # Only ONE episode in TENANT — below support — but two in the other tenant.
        _episode(
            db, content="Ada prefers tea", claims=[_claim()], occurred_at=BASE, tenant_id="tenant-B"
        )
        _episode(
            db, content="Ada prefers tea", claims=[_claim()], occurred_at=BASE, tenant_id="tenant-B"
        )
        db.commit()

    report = _consolidate(session_factory, tenant_id=TENANT)
    assert report.promoted == 0, "the other tenant's episodes must not count here"
    with session_factory() as db:
        assert _facts(db, tenant_id=TENANT) == []
        _ = mine


# ---------------------------------------------------------------------------
# ND-03 lifecycle / ND-12 reversibility
# ---------------------------------------------------------------------------


def test_learning_stage_is_recorded_and_reversible(session_factory):
    """ND-03/ND-12: promotion records stages, and a stage is reversible with the
    full history retained."""
    with session_factory() as db:
        e1 = _episode(db, content="e1", claims=[_claim()], occurred_at=BASE)
        _episode(db, content="e2", claims=[_claim()], occurred_at=BASE + timedelta(hours=1))
        db.commit()

    _consolidate(session_factory)
    with session_factory() as db:
        fact = _facts(db)[0]
        assert (
            current_stage(db, tenant_id=TENANT, memory_kind="semantic", memory_id=fact.id)
            == STAGE_PROMOTED
        )
        assert (
            current_stage(db, tenant_id=TENANT, memory_kind="episodic", memory_id=e1)
            == STAGE_CONSOLIDATING
        )

        # Reverse: archive the fact, then restore it. History keeps every step.
        record_stage_transition(
            db,
            tenant_id=TENANT,
            memory_kind="semantic",
            memory_id=fact.id,
            stage=STAGE_ARCHIVED,
            reason="cold",
        )
        record_stage_transition(
            db,
            tenant_id=TENANT,
            memory_kind="semantic",
            memory_id=fact.id,
            stage=STAGE_PROMOTED,
            reason="restored",
        )
        db.commit()

    with session_factory() as db:
        history = [
            row["stage"]
            for row in stage_history(
                db, tenant_id=TENANT, memory_kind="semantic", memory_id=fact.id
            )
        ]
        assert history == [STAGE_PROMOTED, STAGE_ARCHIVED, STAGE_PROMOTED]
        assert (
            current_stage(db, tenant_id=TENANT, memory_kind="semantic", memory_id=fact.id)
            == STAGE_PROMOTED
        )


def test_consolidation_never_deletes_a_source_episode(session_factory):
    """ND-12: consolidation only promotes; every source episode survives intact."""
    with session_factory() as db:
        ids = {
            _episode(db, content=f"e{i}", claims=[_claim()], occurred_at=BASE + timedelta(hours=i))
            for i in range(2)
        }
        db.commit()

    _consolidate(session_factory)
    with session_factory() as db:
        surviving = set(
            db.execute(select(MemoryEpisodic.id).where(MemoryEpisodic.tenant_id == TENANT))
            .scalars()
            .all()
        )
        assert surviving == ids


# ---------------------------------------------------------------------------
# ND-05 config-driven / ND-10 versioned contract
# ---------------------------------------------------------------------------


def test_min_support_is_config_driven(session_factory, monkeypatch):
    """ND-05: raising the support threshold via config changes behaviour with no
    code change — two episodes that promote at 2 do not promote at 3."""
    with session_factory() as db:
        for i in range(2):
            _episode(db, content=f"e{i}", claims=[_claim()], occurred_at=BASE + timedelta(hours=i))
        db.commit()

    monkeypatch.setenv("MEMORY_CONSOLIDATION_MIN_SUPPORT", "3")
    reset_consolidation_config()
    try:
        report = _consolidate(session_factory)
        assert report.promoted == 0, "config raised the bar to 3; 2 sources is now too few"
        with session_factory() as db:
            assert _facts(db) == []
    finally:
        reset_consolidation_config()


def test_unsupported_contract_major_is_refused(session_factory):
    """ND-10: a compatible consumer reads a v1 row; a higher major is refused."""
    assert_supported_version(1, supported_major=1)  # compatible: no raise
    with pytest.raises(UnsupportedContractVersionError):
        assert_supported_version(2, supported_major=1)

    with session_factory() as db:
        record_provenance_edge(
            db,
            tenant_id=TENANT,
            target_kind="semantic",
            target_id="f1",
            source_kind="episodic",
            source_id="e1",
            method="m",
            confidence=0.5,
        )
        db.commit()
    with session_factory() as db:
        edge = db.execute(select(MemoryConsolidationProvenance)).scalar_one()
        edge.contract_version = 2  # a future writer's row
        db.commit()
    with session_factory() as db:
        with pytest.raises(UnsupportedContractVersionError):
            provenance_for(
                db, tenant_id=TENANT, target_kind="semantic", target_id="f1", supported_major=1
            )


def test_engine_neutral_consolidation_is_deterministic(session_factory):
    """ND-02/ND-03: consolidated state and provenance depend only on stored data
    and are stable across an embedding-engine swap (only the vector changes)."""

    def _run(dim: int) -> dict:
        with session_factory() as db:
            db.execute(text(f"TRUNCATE {', '.join(_TRUNCATE)} RESTART IDENTITY CASCADE"))
            db.commit()
        from app.memory import config as mem_config
        from app.memory import embeddings

        os.environ["MEMORY_EMBEDDING_DIM"] = str(dim)
        mem_config.reset_memory_config()
        embeddings.reset_embedding_provider()
        with session_factory() as db:
            for i in range(2):
                _episode(
                    db, content=f"e{i}", claims=[_claim()], occurred_at=BASE + timedelta(hours=i)
                )
            db.commit()
        _consolidate(session_factory)
        with session_factory() as db:
            fact = _facts(db)[0]
            edges = sorted(
                e.source_id
                for e in provenance_for(
                    db, tenant_id=TENANT, target_kind="semantic", target_id=fact.id
                )
            )
            return {
                "predicate": fact.predicate,
                "object": fact.object_literal,
                "confidence": fact.confidence,
                "sources": sorted(fact.sources),
                "edges": edges,
                "embedding_len": len(fact.embedding),
            }

    try:
        a = _run(64)
        b = _run(16)
    finally:
        os.environ["MEMORY_EMBEDDING_DIM"] = "64"
        from app.memory import config as mem_config
        from app.memory import embeddings

        mem_config.reset_memory_config()
        embeddings.reset_embedding_provider()

    # Everything except the embedding vector is byte-identical across the swap.
    for key in ("predicate", "object", "confidence"):
        assert a[key] == b[key]
    # (episode ids differ per run because they are random; the shape does not.)
    assert len(a["edges"]) == len(b["edges"]) == 2
    assert a["embedding_len"] == 64 and b["embedding_len"] == 16


# ---------------------------------------------------------------------------
# ND-04 procedural learning
# ---------------------------------------------------------------------------


def test_procedural_learning_from_repeated_success(session_factory):
    """ND-04: repeated successful runs of a procedure learn it with provenance;
    a single success does not."""
    proc = {"name": "deploy", "steps": ["build", "test", "ship"], "outcome": "success"}
    with session_factory() as db:
        s1 = _episode(db, content="deployed ok", procedure=proc, occurred_at=BASE)
        s2 = _episode(
            db, content="deployed ok again", procedure=proc, occurred_at=BASE + timedelta(hours=1)
        )
        # A different procedure seen once — must not be learned.
        _episode(
            db,
            content="ran once",
            procedure={"name": "migrate", "steps": ["x"], "outcome": "success"},
            occurred_at=BASE,
        )
        db.commit()

    with session_factory() as db:
        report = consolidate_procedural_in_session(db, tenant_id=TENANT, now=NOW)
        db.commit()
    assert report.promoted == 1
    with session_factory() as db:
        procedures = (
            db.execute(select(MemoryProcedure).where(MemoryProcedure.tenant_id == TENANT))
            .scalars()
            .all()
        )
        assert [p.name for p in procedures] == ["deploy"]
        proc_row = procedures[0]
        assert proc_row.success_count == 2
        edges = provenance_for(
            db, tenant_id=TENANT, target_kind="procedural", target_id=proc_row.id
        )
        assert {e.source_id for e in edges} == {s1, s2}


def test_same_procedure_name_isolated_across_principals(session_factory):
    """Two users may learn the same named procedure without id/index collision."""

    procedure = {"name": "deploy", "steps": ["verify", "ship"], "outcome": "success"}
    with session_factory() as db:
        for user in ("procedure-owner-a", "procedure-owner-b"):
            for index in range(2):
                _episode(
                    db,
                    content=f"{user}-{index}",
                    procedure=procedure,
                    occurred_at=BASE + timedelta(minutes=index),
                    user_id=user,
                )
        db.commit()

    with session_factory() as db:
        report = consolidate_procedural_in_session(db, tenant_id=TENANT, now=NOW)
        db.commit()
        rows = list(
            db.execute(
                select(MemoryProcedure).where(
                    MemoryProcedure.tenant_id == TENANT,
                    MemoryProcedure.name == "deploy",
                )
            ).scalars()
        )

    assert report.promoted == 2
    assert {row.user_id for row in rows} == {"procedure-owner-a", "procedure-owner-b"}
    assert len({row.id for row in rows}) == 2


# ---------------------------------------------------------------------------
# Hybrid retrieval: ND-01, ND-11, ND-09, ND-07/08, ND-08 orphan
# ---------------------------------------------------------------------------


def _v(*head: float) -> list[float]:
    vec = list(head) + [0.0] * (64 - len(head))
    return vec[:64]


def test_hybrid_retrieval_reaches_high_relevance_old_memory(session_factory):
    """ND-01/ND-11: a high-relevance OLD memory is retrieved because each channel
    selects in the query without recency truncation. A recency-truncated pool
    would miss it — the control proves the base bug."""
    query = _v(1.0)
    with session_factory() as db:
        old_id = _episode(
            db, content="the crucial old fact", claims=None, occurred_at=BASE, embedding=query
        )
        # 20 newer, low-relevance memories (orthogonal vector).
        newer = []
        for i in range(20):
            newer.append(
                _episode(
                    db,
                    content=f"recent noise {i}",
                    occurred_at=BASE + timedelta(days=1, minutes=i),
                    embedding=_v(0.0, 1.0),
                )
            )
        db.commit()

    with session_factory() as db:
        result = hybrid_recall(
            db,
            tenant_id=TENANT,
            user_id=USER,
            query_text="crucial old fact",
            query_vector=query,
            limit=5,
        )
        assert old_id in result.ids, "the high-relevance old memory must be reachable"

        # Control: a recency-truncated candidate pool (top-5 most recent) excludes it.
        recent5 = set(
            db.execute(
                select(MemoryEpisodic.id)
                .where(MemoryEpisodic.tenant_id == TENANT)
                .order_by(MemoryEpisodic.occurred_at.desc())
                .limit(5)
            )
            .scalars()
            .all()
        )
        assert old_id not in recent5, "control: recency truncation would drop the old memory"


def test_channels_apply_scope_before_their_limit(session_factory):
    """ND-09: tenant and user scope run in the query, so a higher-relevance row
    from another user/tenant never enters a channel's pool."""
    query = _v(1.0)
    with session_factory() as db:
        mine = _episode(
            db, content="my fact about tea", occurred_at=BASE, embedding=_v(0.9, 0.1), user_id=USER
        )
        # Same content, PERFECT relevance, but other user and other tenant.
        _episode(
            db, content="my fact about tea", occurred_at=BASE, embedding=query, user_id="user-OTHER"
        )
        _episode(
            db,
            content="my fact about tea",
            occurred_at=BASE,
            embedding=query,
            tenant_id="tenant-OTHER",
            user_id=USER,
        )
        db.commit()

    with session_factory() as db:
        result = hybrid_recall(
            db,
            tenant_id=TENANT,
            user_id=USER,
            query_text="fact about tea",
            query_vector=query,
            limit=10,
        )
        assert result.ids == [mine], "only the in-scope memory is retrievable"


def test_retrieval_degrades_by_name_when_a_channel_is_down(session_factory):
    """ND-07/ND-08: a missing channel degrades the result explicitly by name
    rather than silently returning a single-channel answer as complete."""
    with session_factory() as db:
        mid = _episode(
            db, content="findable by lexical search", occurred_at=BASE, embedding=_v(1.0)
        )
        db.commit()

    with session_factory() as db:
        # No query vector: the vector channel is unavailable.
        result = hybrid_recall(
            db,
            tenant_id=TENANT,
            user_id=USER,
            query_text="findable lexical",
            query_vector=None,
            limit=5,
        )
        assert result.degraded is True
        assert result.degraded_channels == ("vector",)
        assert "lexical" in result.channels_used
        assert mid in result.ids

        # Neither channel can run.
        both = hybrid_recall(
            db, tenant_id=TENANT, user_id=USER, query_text="", query_vector=None, limit=5
        )
        assert set(both.degraded_channels) == {"vector", "lexical"}
        assert both.hits == []

    # The named-channel signal is carried on the exception too.
    with session_factory() as db:
        with pytest.raises(ChannelUnavailable) as exc:
            vector_channel(
                db,
                tenant_id=TENANT,
                user_id=USER,
                query_vector=None,
                config=get_consolidation_config(),
            )
        assert exc.value.channel == "vector"


def test_orphaned_index_entry_is_not_returned(session_factory):
    """ND-08: a fused id with no live backing row is dropped, never returned."""
    with session_factory() as db:
        real = _episode(db, content="a real live memory", occurred_at=BASE, embedding=_v(1.0))
        db.commit()

    with session_factory() as db:
        orphan = uuid.uuid4().hex  # no row exists for this id
        hits = fuse_and_validate(
            db,
            tenant_id=TENANT,
            user_id=USER,
            vector_ranked=[(orphan, 1.0), (real, 0.5)],
            lexical_ranked=[],
            config=get_consolidation_config(),
            limit=10,
        )
        ids = [h.id for h in hits]
        assert orphan not in ids, "an orphaned index entry must not surface"
        assert ids == [real]


# ---------------------------------------------------------------------------
# End-to-end: consolidation output mirrors to Qdrant through the drain
# ---------------------------------------------------------------------------


def test_consolidated_semantic_fact_projects_from_governed_source_authority(session_factory):
    """ND-06: admitted derivation projects without becoming verified truth.

    The consolidation boundary proves one principal/workspace authority scope,
    preserves every source and labels the result as derived. That is sufficient
    authority for a rebuildable projection, but not for epistemic promotion.
    """
    with session_factory() as db:
        for i in range(2):
            _episode(db, content=f"e{i}", claims=[_claim()], occurred_at=BASE + timedelta(hours=i))
        db.commit()

    _consolidate(session_factory)
    with session_factory() as db:
        fact_id = _facts(db)[0].id

    fake = FakeQdrant()
    worker = OutboxDrain(fake, session_factory=session_factory)
    report = worker.drain_until_empty()
    semantic_collection = get_memory_config().qdrant_collection_semantic
    assert report.batches == 1
    assert report.upserted == 1
    assert fake.has(semantic_collection, fact_id)
    assert worker.pending_count() == 0
    with session_factory() as db:
        effect = db.execute(
            select(MemoryOutbox).where(
                MemoryOutbox.kind == MemoryKind.SEMANTIC.value,
                MemoryOutbox.target_id == fact_id,
            )
        ).scalar_one()
        assert effect.processed_at is not None
        assert effect.refused_at is None
        assert effect.last_error is None
