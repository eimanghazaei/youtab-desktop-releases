"""WP-12 blocking proof on real PostgreSQL and a real Qdrant server."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime

import pytest
from app.db.database import SessionLocal, engine
from app.memory.authority import (
    MemoryConsentBasis,
    MemoryOperation,
    MemoryPurpose,
    MemoryRetentionClass,
    personal_write_authority,
)
from app.memory.bus import MemoryBus
from app.memory.config import MemoryConfig
from app.memory.consolidation_engine.config import ConsolidationConfig
from app.memory.consolidation_engine.jobs import (
    consolidate_episodic_to_semantic_in_session,
    consolidate_procedural_in_session,
)
from app.memory.contradiction.models import MemorySupersession
from app.memory.legacy_backfill import run_legacy_ownership_backfill
from app.memory.models import (
    MemoryEntity,
    MemoryGraphProjection,
    MemoryOutbox,
    MemoryProcedure,
    MemorySemantic,
)
from app.memory.outbox_drain import OutboxDrain
from app.memory.pii import RegexPIIDetector
from app.memory.store import MemoryStore
from app.memory.types import (
    EventSource,
    MemoryEvent,
    MemoryKind,
    MemoryRef,
    MemoryScope,
    RecallQuery,
    RedactionState,
)
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sqlalchemy import select, text

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql" or not os.getenv("QDRANT_URL"),
    reason="set DATABASE_URL to PostgreSQL and QDRANT_URL to real Qdrant",
)


class _Embedding:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class _Importance:
    name = "wp12-evidence"

    def score(self, _event: MemoryEvent) -> float:
        return 1.0


def _seed_episode(store: MemoryStore, tenant: str, user: str, index: int) -> str:
    event = MemoryEvent(
        scope=MemoryScope(tenant_id=tenant, user_id=user),
        authority=personal_write_authority(
            tenant_id=tenant,
            user_id=user,
            agent_id=None,
            operation=MemoryOperation.WRITE,
            purpose=MemoryPurpose.CONSOLIDATION,
            consent_basis=MemoryConsentBasis.GOVERNED_MAINTENANCE,
            retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
            source_surface="wp12-real-evidence",
            correlation_id=f"wp12:{tenant}:{user}:{index}",
        ),
        kind=MemoryKind.EPISODIC,
        source=EventSource.OBSERVATION,
        content=f"fact and procedure {index}",
        provenance={
            "claims": [
                {"subject": f"subject-{index}", "predicate": "is", "object": f"value-{index}"}
            ],
            "procedure": {
                "name": f"procedure-{index}",
                "steps": [{"action": f"step-{index}"}],
                "outcome": "success",
            },
        },
    )
    return str(
        store.insert_episodic(
            event=event,
            embedding=[1.0, 0.0, 0.0, 0.0],
            importance=1.0,
            redacted_content=event.content,
            redaction_state=RedactionState.NONE,
            pii_flags=[],
        ).id
    )


def _delete_authority(tenant: str, user: str, target_id: str):
    return personal_write_authority(
        tenant_id=tenant,
        user_id=user,
        agent_id=None,
        operation=MemoryOperation.DELETE,
        purpose=MemoryPurpose.LIFECYCLE,
        consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,
        retention_class=MemoryRetentionClass.USER_MANAGED,
        source_surface="wp12-governance-removal-evidence",
        correlation_id=f"wp12-delete:{target_id}",
    )


def _build_world(monkeypatch):
    suffix = uuid.uuid4().hex
    tenant, alice, bob = f"tenant-{suffix}", f"alice-{suffix}", f"bob-{suffix}"
    store = MemoryStore()
    for index in range(7):
        _seed_episode(store, tenant, alice, index)
    _seed_episode(store, tenant, bob, 99)
    monkeypatch.setattr(
        "app.memory.consolidation_engine.jobs._embed", lambda _text: [1.0, 0.0, 0.0, 0.0]
    )
    config = ConsolidationConfig(min_support=1, procedure_min_support=1)
    with SessionLocal() as db:
        now = datetime.now(UTC)
        consolidate_episodic_to_semantic_in_session(db, tenant_id=tenant, now=now, config=config)
        consolidate_procedural_in_session(db, tenant_id=tenant, now=now, config=config)
        db.commit()
    bus = MemoryBus(
        store=store,
        embeddings=_Embedding(),
        importance=_Importance(),
        pii=RegexPIIDetector(),
        config=MemoryConfig(
            recall_top_k1=4,
            recall_top_k3=2,
            alpha_relevance=0.0,
            beta_recency=1.0,
            gamma_importance=0.0,
            delta_over_recall=0.0,
        ),
    )
    return tenant, alice, bob, bus


@pytest.mark.asyncio
async def test_canonical_semantic_procedural_recall_continues_and_denies_cross_principal(
    monkeypatch,
):
    tenant, alice, bob, bus = _build_world(monkeypatch)
    with SessionLocal() as db:
        semantic = list(
            db.execute(
                select(MemorySemantic)
                .where(MemorySemantic.tenant_id == tenant, MemorySemantic.user_id == alice)
                .order_by(MemorySemantic.id)
            ).scalars()
        )
        procedural = list(
            db.execute(
                select(MemoryProcedure)
                .where(MemoryProcedure.tenant_id == tenant, MemoryProcedure.user_id == alice)
                .order_by(MemoryProcedure.id)
            ).scalars()
        )
        # Adversarial cross-kind duplicate: page-local dedup may suppress one
        # representation, but the suppressed canonical record must remain on
        # the stable per-kind frontier and appear on a later page.
        duplicate_procedure = procedural[1]
        duplicate_content = (
            f"{duplicate_procedure.name}: {duplicate_procedure.description or ''}\n"
            f"{json.dumps(duplicate_procedure.steps, sort_keys=True)}"
        ).strip()
        duplicate_entity_id = f"{tenant}:cross-kind-duplicate"
        db.add(
            MemoryEntity(
                id=duplicate_entity_id,
                tenant_id=tenant,
                name=duplicate_content,
                kind="adversarial-cross-kind-duplicate",
            )
        )
        semantic[2].subject_id = duplicate_entity_id
        semantic[2].predicate = ""
        semantic[2].object_literal = None
        semantic[2].object_id = None
        semantic[0].memory_lifecycle_state = "archived"
        db.add_all(
            [
                MemorySupersession(
                    id=str(uuid.uuid4()),
                    tenant_id=tenant,
                    user_id=alice,
                    superseded_kind="semantic",
                    superseded_id=semantic[1].id,
                    superseding_kind="semantic",
                    superseding_id=semantic[2].id,
                    confidence=1.0,
                    provenance={"test": "wp12"},
                ),
                MemorySupersession(
                    id=str(uuid.uuid4()),
                    tenant_id=tenant,
                    user_id=alice,
                    superseded_kind="procedural",
                    superseded_id=procedural[0].id,
                    superseding_kind="procedural",
                    superseding_id=procedural[1].id,
                    confidence=1.0,
                    provenance={"test": "wp12"},
                ),
            ]
        )
        db.commit()
    query = RecallQuery(
        scope=MemoryScope(tenant_id=tenant, user_id=alice),
        query_text="facts and procedures",
        kinds=[MemoryKind.SEMANTIC, MemoryKind.PROCEDURAL],
        limit=2,
    )
    hits = []
    continuation = None
    while True:
        page = await bus.recall(query.model_copy(update={"continuation": continuation}))
        hits.extend(page.hits)
        continuation = page.continuation
        if continuation is None:
            break
    assert len(hits) == 11
    assert len({(hit.kind, hit.id) for hit in hits}) == 11
    assert {hit.kind for hit in hits} == {MemoryKind.SEMANTIC, MemoryKind.PROCEDURAL}
    assert all(hit.epistemic_status == "derived" for hit in hits)
    assert {hit.provenance_label for hit in hits} == {
        "consolidated_claim",
        "learned_procedure",
    }
    denied = await bus.recall(
        query.model_copy(update={"scope": MemoryScope(tenant_id=tenant, user_id=bob)})
    )
    assert len(denied.hits) == 2
    assert all("99" in hit.content for hit in denied.hits)


def test_legacy_backfill_crash_resume_idempotency_and_ambiguous_quarantine():
    suffix = uuid.uuid4().hex
    tenant, user = f"backfill-{suffix}", f"owner-{suffix}"
    store = MemoryStore()
    source_id = _seed_episode(store, tenant, user, 1)
    with SessionLocal() as db:
        entity_id = str(uuid.uuid4())
        db.add(MemoryEntity(id=entity_id, tenant_id=tenant, name="legacy", kind="concept"))
        db.add_all(
            [
                MemorySemantic(
                    id=str(uuid.uuid4()),
                    tenant_id=tenant,
                    subject_id=entity_id,
                    predicate="is",
                    object_literal="owned",
                    sources=[source_id],
                    governance_state="unresolved",
                ),
                MemorySemantic(
                    id=str(uuid.uuid4()),
                    tenant_id=tenant,
                    subject_id=entity_id,
                    predicate="is",
                    object_literal="ambiguous",
                    sources=[],
                    governance_state="unresolved",
                ),
            ]
        )
        db.commit()
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_legacy_ownership_backfill(page_size=1, crash_after_pages=1)
    resumed = run_legacy_ownership_backfill(page_size=1)
    repeated = run_legacy_ownership_backfill(page_size=1)
    assert resumed.scanned >= 1
    assert repeated.scanned == repeated.admitted == repeated.unresolved == 0
    with SessionLocal() as db:
        states = set(
            db.execute(
                select(MemorySemantic.governance_state).where(MemorySemantic.tenant_id == tenant)
            ).scalars()
        )
        quarantine = db.execute(
            text("SELECT count(*) FROM memory_legacy_ownership_quarantine WHERE tenant_id=:tenant"),
            {"tenant": tenant},
        ).scalar_one()
    assert states == {"admitted", "quarantined"}
    assert quarantine == 1


def test_real_qdrant_projection_parity_and_tombstone_dominance(monkeypatch):
    tenant, alice, _bob, _bus = _build_world(monkeypatch)
    suffix = uuid.uuid4().hex
    config = MemoryConfig(
        embedding_dim=4,
        qdrant_collection_semantic=f"wp12_semantic_{suffix}",
        qdrant_collection_procedural=f"wp12_procedural_{suffix}",
        qdrant_collection_episodic=f"wp12_episodic_{suffix}",
        qdrant_collection_reflective=f"wp12_reflective_{suffix}",
    )
    client = QdrantClient(url=os.environ["QDRANT_URL"])
    drain = OutboxDrain(client, config=config)
    while drain.drain_once(batch_size=100).batches:
        pass
    with SessionLocal() as db:
        semantic = list(
            db.execute(
                select(MemorySemantic).where(
                    MemorySemantic.tenant_id == tenant, MemorySemantic.user_id == alice
                )
            ).scalars()
        )
        procedural = list(
            db.execute(
                select(MemoryProcedure).where(
                    MemoryProcedure.tenant_id == tenant, MemoryProcedure.user_id == alice
                )
            ).scalars()
        )
    sem_points, _ = client.scroll(config.qdrant_collection_semantic, limit=100, with_payload=True)
    proc_points, _ = client.scroll(
        config.qdrant_collection_procedural, limit=100, with_payload=True
    )
    scoped_sem = {
        str(point.id)
        for point in sem_points
        if point.payload["tenant_id"] == tenant and point.payload["user_id"] == alice
    }
    scoped_proc = {
        str(point.id)
        for point in proc_points
        if point.payload["tenant_id"] == tenant and point.payload["user_id"] == alice
    }
    assert scoped_sem == {row.id for row in semantic}
    assert scoped_proc == {row.id for row in procedural}
    semantic_victim, procedural_victim = semantic[0], procedural[0]
    with SessionLocal() as db:
        now = datetime.now(UTC)
        for model, victim, kind in (
            (MemorySemantic, semantic_victim, "semantic"),
            (MemoryProcedure, procedural_victim, "procedural"),
        ):
            row = db.get(model, victim.id)
            row.memory_lifecycle_state = "forgotten"
            row.forgotten_at = row.content_erased_at = now
            row.tombstone_id = str(uuid.uuid4())
            # Deliberately enqueue the obsolete upsert after the delete truth:
            # apply-time reconciliation must make the tombstone dominate.
            db.add(
                MemoryOutbox(
                    tenant_id=tenant,
                    kind=kind,
                    target_id=row.id,
                    authority_decision_id=row.authority_decision_id,
                    operation="upsert",
                    payload={"id": row.id, "kind": kind},
                )
            )
        db.commit()
    while drain.drain_once(batch_size=100).batches:
        pass
    assert client.retrieve(config.qdrant_collection_semantic, ids=[semantic_victim.id]) == []
    assert client.retrieve(config.qdrant_collection_procedural, ids=[procedural_victim.id]) == []
    with SessionLocal() as db:
        graph_ids = set(
            db.execute(
                select(MemoryGraphProjection.memory_id).where(
                    MemoryGraphProjection.tenant_id == tenant,
                    MemoryGraphProjection.user_id == alice,
                )
            ).scalars()
        )
    assert semantic_victim.id not in graph_ids
    assert procedural_victim.id not in graph_ids

    # Governance loss must never strand a previously published derived point.
    # The obsolete upsert is intentionally older than the lifecycle delete:
    # admission blocks republication, while delete remains independently
    # claimable and converges Qdrant plus the graph to absence.
    quarantine_victim = semantic[3]
    with SessionLocal() as db:
        row = db.get(MemorySemantic, quarantine_victim.id)
        row.governance_state = "quarantined"
        db.add(
            MemoryOutbox(
                tenant_id=tenant,
                kind=MemoryKind.SEMANTIC.value,
                target_id=row.id,
                authority_decision_id=row.authority_decision_id,
                operation="upsert",
                payload={"id": row.id, "kind": MemoryKind.SEMANTIC.value},
            )
        )
        db.commit()
    outcome = MemoryStore().erase(
        MemoryRef(
            id=uuid.UUID(quarantine_victim.id),
            kind=MemoryKind.SEMANTIC,
            tenant_id=tenant,
        ),
        "governance_quarantine",
        authority=_delete_authority(tenant, alice, quarantine_victim.id),
    )
    # Durable erasure truthfully remains partial until the asynchronous mirror
    # effect is reconciled; the drain below supplies that missing postcondition.
    assert outcome.paths_unexcluded == ("qdrant.vector_mirror",)
    while drain.drain_once(batch_size=100).batches:
        pass
    assert client.retrieve(config.qdrant_collection_semantic, ids=[quarantine_victim.id]) == []
    with SessionLocal() as db:
        queued = list(
            db.execute(
                select(MemoryOutbox).where(
                    MemoryOutbox.tenant_id == tenant,
                    MemoryOutbox.kind == MemoryKind.SEMANTIC.value,
                    MemoryOutbox.target_id == quarantine_victim.id,
                )
            ).scalars()
        )
        graph = db.get(
            MemoryGraphProjection,
            (tenant, alice, "", MemoryKind.SEMANTIC.value, quarantine_victim.id),
        )
    assert any(row.operation == "delete" and row.processed_at is not None for row in queued)
    assert any(row.operation == "upsert" and row.processed_at is None for row in queued)
    assert graph is None

    stale_id, foreign_id = str(uuid.uuid4()), str(uuid.uuid4())
    client.upsert(
        config.qdrant_collection_semantic,
        points=[
            PointStruct(
                id=stale_id,
                vector=[1.0, 0.0, 0.0, 0.0],
                payload={
                    "tenant_id": tenant,
                    "user_id": alice,
                    "workspace_id": None,
                },
            ),
            PointStruct(
                id=foreign_id,
                vector=[1.0, 0.0, 0.0, 0.0],
                payload={
                    "tenant_id": tenant,
                    "user_id": alice,
                    "workspace_id": "foreign-workspace",
                },
            ),
        ],
    )
    drain.rebuild_scope(tenant_id=tenant, user_id=alice, workspace_id=None)
    assert client.retrieve(config.qdrant_collection_semantic, ids=[stale_id]) == []
    assert client.retrieve(config.qdrant_collection_semantic, ids=[foreign_id]) != []
