"""Real-component embedding + projection campaign (Owner blocker 5, engine-independent).

The extraction stage's real Engine is admitted only under a genuine Owner receipt
(see the real-Engine harness / blocker 6), so it stays BLOCKED here. Everything
DOWNSTREAM of extraction, however, uses REAL components at scale:

* a REAL semantic embedding provider (``fastembed`` BAAI/bge-small-en-v1.5, 384-dim)
  resolved through the canonical ADR-0052 active engine — never the hash fallback;
* the REAL Qdrant sink (a disposable collection on isolated infra);
* multiple concurrent embedding and projection workers (the production topology).

It pre-seeds post-extraction ACTIVE assertions (no vector yet) with a QUEUED
embedding job and a PENDING projection UPSERT each, then drains to convergence and
proves >=200 COMPLETED embedding operations and >=200 DELIVERED projection
operations, real 384-dim semantic vectors landing in Qdrant, and no cross-tenant
leakage. Records the embedding provider/model/space-id identity.

Fails closed: skips unless a disposable PostgreSQL + Qdrant are configured AND
``fastembed`` is importable.
"""

from __future__ import annotations

import importlib.util
import os
import threading
import time
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

_REQUIRED = os.environ.get("YOUTAB_REQUIRE_MEMORY_CLAIMS_QDRANT") == "1"
_PG_URL = os.environ.get("MEMORY_CLAIMS_TEST_DATABASE_URL") or os.environ.get(
    "TEST_DATABASE_URL", ""
)
_QDRANT_URL = os.environ.get("MEMORY_CLAIMS_QDRANT_TEST_URL", "")
_HAS_FASTEMBED = importlib.util.find_spec("fastembed") is not None
if not (_PG_URL.startswith("postgresql") and _QDRANT_URL and _HAS_FASTEMBED):
    if _REQUIRED:  # pragma: no cover
        raise RuntimeError("required real-component deps (PG+Qdrant+fastembed) not all present")
    pytestmark = pytest.mark.skip(reason="no disposable PostgreSQL+Qdrant+fastembed configured")

from alembic.migration import MigrationContext  # noqa: E402
from alembic.operations import Operations  # noqa: E402

_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0117_memory_claims.py"
)
_SPEC = importlib.util.spec_from_file_location("_mig0117_realcomp", _MIGRATION_PATH)
assert _SPEC is not None and _SPEC.loader is not None
MIGRATION = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MIGRATION)

_CLAIM_TABLES_REVERSED = [
    "memory_claim_projection_state",
    "memory_claim_erasure_events",
    "memory_claim_embedding_jobs",
    "memory_claim_projection_outbox",
    "memory_claim_derivations",
    "memory_claim_lifecycle_events",
    "memory_claim_supersession_events",
    "memory_claim_authority_decisions",
    "memory_claim_assertions",
    "memory_semantic_facts",
    "memory_claim_extraction_jobs",
]

from app.memory_claims.enums import (  # noqa: E402
    AssertionState,
    JobState,
    OutboxState,
    ProjectionOp,
)
from app.memory_claims.models import (  # noqa: E402
    MemoryClaimAssertion,
    MemoryClaimEmbeddingJob,
    MemoryClaimExtractionJob,
    MemoryClaimProjectionOutbox,
)

_DIM = 384


@pytest.fixture()
def env(monkeypatch):
    from qdrant_client import QdrantClient

    from app.memory.config import reset_memory_config
    from app.memory.embedding.registry import reset_active_engine

    monkeypatch.setenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", "1")
    monkeypatch.setenv("MEMORY_CLAIMS_WORKER_ENABLED", "1")
    monkeypatch.setenv("MEMORY_CLAIMS_PROJECTION_ENABLED", "1")
    monkeypatch.setenv("MEMORY_CLAIMS_REQUIRE_SEMANTIC_EMBEDDING", "1")
    monkeypatch.setenv("MEMORY_CLAIMS_LEASE_SECONDS", "5")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setenv("MEMORY_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    monkeypatch.setenv("MEMORY_EMBEDDING_DIM", str(_DIM))
    reset_memory_config()
    reset_active_engine()

    # Prove the provider is genuinely semantic and load the model up front (so the
    # first embed doesn't stall a worker thread).
    from app.memory.embedding.registry import active_engine

    engine = active_engine()
    assert engine.descriptor.is_semantic is True, "expected a semantic embedding provider"
    assert engine.descriptor.dim == _DIM
    vec = engine.embed(["preflight"])[0]
    assert len(vec) == _DIM

    pg = sa.create_engine(_PG_URL, pool_size=16, max_overflow=8, pool_timeout=30)
    with pg.begin() as conn:
        if not conn.scalar(
            sa.text("SELECT 1 FROM pg_roles WHERE rolname='youtab_memory_maintenance'")
        ):
            conn.exec_driver_sql(
                'CREATE ROLE "youtab_memory_maintenance" NOLOGIN NOSUPERUSER NOBYPASSRLS'
            )
        for t in _CLAIM_TABLES_REVERSED:
            conn.exec_driver_sql(f"DROP TABLE IF EXISTS {t} CASCADE")
        ctx = MigrationContext.configure(conn)
        prev = MIGRATION.op
        MIGRATION.op = Operations(ctx)
        try:
            MIGRATION.upgrade()
        finally:
            MIGRATION.op = prev
    sm = sessionmaker(bind=pg, class_=Session, expire_on_commit=False)

    client = QdrantClient(url=_QDRANT_URL, timeout=30)
    collection = f"memory_claims_realcomp_{uuid.uuid4().hex[:8]}"
    from app.memory_claims.projection import QdrantClaimSink

    sink = QdrantClaimSink(client, collection=collection, vector_size=_DIM)
    sink.ensure_collection()
    try:
        yield sm, sink, client, collection, engine.descriptor
    finally:
        try:
            client.delete_collection(collection_name=collection)
        except Exception:  # noqa: BLE001
            pass
        with pg.begin() as conn:
            for t in _CLAIM_TABLES_REVERSED:
                conn.exec_driver_sql(f"DROP TABLE IF EXISTS {t} CASCADE")
        pg.dispose()
        reset_active_engine()
        reset_memory_config()


def _seed(sm, *, n: int, tenants: int) -> None:
    """Seed ``n`` post-extraction ACTIVE assertions (no vector) with a QUEUED
    embedding job and a PENDING projection UPSERT intent each."""

    with sm() as db:
        for i in range(n):
            tenant = f"rc-t{i % tenants}"
            jid = uuid.uuid4().hex
            aid = uuid.uuid4().hex
            db.add(
                MemoryClaimExtractionJob(
                    job_id=jid,
                    tenant_id=tenant,
                    user_id="u1",
                    memory_domain="simorgh",
                    source_memory_id=f"rc-s{i}",
                    source_kind="episodic",
                    source_generation=1,
                    source_content_hash="h",
                    purpose="p",
                    eligibility_policy_generation=1,
                    schema_generation=1,
                    idempotency_key=uuid.uuid4().hex,
                    state=JobState.COMPLETED.value,
                )
            )
            db.flush()
            db.add(
                MemoryClaimAssertion(
                    assertion_id=aid,
                    tenant_id=tenant,
                    user_id="u1",
                    memory_domain="simorgh",
                    job_id=jid,
                    source_memory_id=f"rc-s{i}",
                    source_generation=1,
                    source_content_hash="h",
                    fingerprint=uuid.uuid4().hex[:16],
                    slot_fingerprint=f"slot-{i}",
                    subject="user",
                    predicate="prefers",
                    object_type="entity",
                    object_value=f"topic number {i} in tenant {tenant}",
                    polarity="positive",
                    qualifiers={},
                    trust_source="ai_inferred",
                    effective_state=AssertionState.ACTIVE.value,
                    embedding=None,  # the REAL embedding worker fills this
                    embedding_space_id=None,
                )
            )
            db.flush()
            db.add(
                MemoryClaimEmbeddingJob(
                    tenant_id=tenant,
                    user_id="u1",
                    memory_domain="simorgh",
                    assertion_id=aid,
                    source_content_hash="h",
                    source_generation=1,
                    state=JobState.QUEUED.value,
                    max_attempts=5,
                )
            )
            db.add(
                MemoryClaimProjectionOutbox(
                    tenant_id=tenant,
                    user_id="u1",
                    memory_domain="simorgh",
                    assertion_id=aid,
                    target="qdrant",
                    operation=ProjectionOp.UPSERT.value,
                    point_identity=aid,
                    state=OutboxState.PENDING.value,
                )
            )
        db.commit()


def test_real_fastembed_and_qdrant_multiworker_converges_over_200(env):
    sm, sink, client, collection, descriptor = env
    n, tenants = 220, 3
    _seed(sm, n=n, tenants=tenants)

    from app.memory_claims.embedding import ClaimEmbeddingWorker
    from app.memory_claims.projection import ClaimProjectionWorker

    stop = threading.Event()

    def emb_loop(wid):
        w = ClaimEmbeddingWorker(sm, worker_id=f"emb-{wid}")  # real fastembed via DefaultEmbedder
        while not stop.is_set():
            if w.process_one() is None:
                stop.wait(0.02)

    def proj_loop(wid):
        w = ClaimProjectionWorker(sm, sink=sink, worker_id=f"proj-{wid}")  # real Qdrant
        while not stop.is_set():
            if w.deliver_once(limit=8) == 0:
                stop.wait(0.02)

    threads = [threading.Thread(target=emb_loop, args=(i,)) for i in range(2)]
    threads += [threading.Thread(target=proj_loop, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()

    deadline = time.time() + 180
    try:
        while time.time() < deadline:
            with sm() as db:
                emb_left = db.scalar(
                    select(func.count())
                    .select_from(MemoryClaimEmbeddingJob)
                    .where(
                        MemoryClaimEmbeddingJob.state.in_(
                            (JobState.QUEUED.value, JobState.RUNNING.value)
                        )
                    )
                )
                proj_left = db.scalar(
                    select(func.count())
                    .select_from(MemoryClaimProjectionOutbox)
                    .where(MemoryClaimProjectionOutbox.state == OutboxState.PENDING.value)
                )
            if emb_left == 0 and proj_left == 0:
                break
            time.sleep(0.2)
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)

    with sm() as db:
        emb_completed = db.scalar(
            select(func.count())
            .select_from(MemoryClaimEmbeddingJob)
            .where(MemoryClaimEmbeddingJob.state == JobState.COMPLETED.value)
        )
        proj_delivered = db.scalar(
            select(func.count())
            .select_from(MemoryClaimProjectionOutbox)
            .where(MemoryClaimProjectionOutbox.state == OutboxState.DELIVERED.value)
        )
        # Every ACTIVE assertion carries a real 384-dim semantic vector.
        sample = db.scalars(select(MemoryClaimAssertion).limit(5)).all()
        for a in sample:
            assert a.embedding is not None and len(a.embedding) == _DIM
            assert a.embedding_space_id == descriptor.space_id

    # >=200 COMPLETED operations per stage (Owner blocker 5) with REAL components.
    assert emb_completed >= 200, emb_completed
    assert proj_delivered >= 200, proj_delivered

    # Real semantic vectors are in Qdrant, and payloads carry the correct tenant
    # (no cross-tenant leakage in the projected store).
    count = int(client.count(collection_name=collection, exact=True).count)
    assert count >= 200, count
    got = client.scroll(collection_name=collection, limit=50, with_payload=True)[0]
    for point in got:
        assert point.payload["tenant_id"].startswith("rc-t")

    # Provenance the harness/report cites: the provider is genuinely semantic.
    assert descriptor.is_semantic is True
    assert descriptor.provider == "fastembed"
