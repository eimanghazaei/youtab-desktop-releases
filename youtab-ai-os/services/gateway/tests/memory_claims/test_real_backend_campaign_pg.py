"""Combined real-backend reliability campaign (Owner §10 scale seam).

This runs the SAME concurrent, multi-tenant, fault-injected multi-worker campaign
as :mod:`test_multiworker_campaign_pg` — Engine-outage retries, crashed-worker
lease reclaim, reordered projection delivery and mid-flight source erasure — but
with the two production components INJECTED through the new campaign seams:

* the REAL semantic embedder (``fastembed`` BAAI/bge-small-en-v1.5, 384-dim),
  resolved through the canonical ADR-0052 active engine — never the hash fallback;
* the REAL Qdrant sink (a disposable collection on isolated infra).

So embedding and projection run on real backends against real PostgreSQL, under
concurrency and fault injection, and the run must still converge EXACTLY ONCE with
NO CROSS-TENANT LEAKAGE, >=200 COMPLETED operations per stage, real 384-dim vectors
landing in Qdrant, measured latency percentiles and a non-zero peak backlog. The
extraction Engine stays the deterministic campaign stand-in (a real extraction
Engine is admitted only under an Owner receipt — blocker 6), so this proves the
whole DOWNSTREAM pipeline on real components at scale.

Fails closed: skips unless a disposable PostgreSQL + Qdrant are configured AND
``fastembed`` is importable.
"""

from __future__ import annotations

import importlib.util
import os
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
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
_SPEC = importlib.util.spec_from_file_location("_mig0117_realcampaign", _MIGRATION_PATH)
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

_DIM = 384


@pytest.fixture()
def env(monkeypatch):
    from qdrant_client import QdrantClient

    from app.memory.config import reset_memory_config
    from app.memory.embedding.registry import active_engine, reset_active_engine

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

    engine = active_engine()
    assert engine.descriptor.is_semantic is True, "expected a semantic embedding provider"
    assert engine.descriptor.dim == _DIM
    assert len(engine.embed(["preflight"])[0]) == _DIM  # load the model up front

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
    collection = f"memory_claims_campaign_{uuid.uuid4().hex[:8]}"
    from app.memory_claims.projection import QdrantClaimSink

    sink = QdrantClaimSink(client, collection=collection, vector_size=_DIM)
    sink.ensure_collection()
    try:
        yield sm, pg, sink, client, collection, engine.descriptor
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


def test_real_fastembed_and_qdrant_campaign_converges_over_200(env):
    sm, pg, sink, client, collection, descriptor = env

    from app.memory_claims.campaign import run_multiworker_campaign
    from app.memory_claims.embedding import DefaultEmbedder

    seed = 424242
    # >=200 COMPLETED per stage AFTER ~10% mid-flight erasure: 270 sources leave
    # ~243 non-erased, comfortably over the floor. A real sink has no synthetic
    # fail window, so sink_fail_calls=0; Engine-outage, crashed-worker lease and
    # source-erasure faults are unchanged (they are DB/worker-level, not the sink).
    report = run_multiworker_campaign(
        pg,
        sm,
        seed=seed,
        tenants=3,
        sources=270,
        extraction_workers=4,
        embedding_workers=2,
        projection_workers=2,
        erasure_workers=2,
        outage_calls=15,
        sink_fail_calls=0,
        crashed_jobs=8,
        erase_fraction=0.10,
        max_seconds=180.0,
        embedder=DefaultEmbedder(),
        sink=sink,
    )

    # Every reliability invariant holds under concurrency + fault injection.
    assert all(report.invariants.values()), report.invariants

    c = report.counters
    # >=200 COMPLETED operations per stage on REAL components (Owner blocker 5/§10).
    assert c["extraction_completed"] >= 200, c["extraction_completed"]
    assert c["embedding_completed"] >= 200, c["embedding_completed"]
    assert c["projection_delivered"] >= 200, c["projection_delivered"]
    # Fault injection actually bit and the pipeline recovered: outage forced retries
    # and crashed jobs were reclaimed, yet the run still converged exactly once.
    assert c["retried_jobs"] > 0, c
    assert c["crashed_jobs_injected"] == 8, c
    assert c["erase_requested"] > 0 and c["erased_jobs"] > 0, c

    # Latency percentiles and backlog were actually measured (not None / not zero).
    metrics = {m["name"]: m for m in report.metrics}
    for name in (
        "write_latency_p95_ms",
        "extraction_service_p95_ms",
        "embedding_service_p95_ms",
        "projection_service_p95_ms",
        "queue_to_complete_lag_p95_ms",
    ):
        assert metrics[name]["value"] is not None, name
    assert metrics["peak_backlog"]["value"] > 0, metrics["peak_backlog"]

    # Real 384-dim semantic vectors landed in Qdrant, tenant-isolated in the store.
    count = int(client.count(collection_name=collection, exact=True).count)
    assert count >= 200, count
    points = client.scroll(collection_name=collection, limit=64, with_payload=True)[0]
    for point in points:
        assert point.payload["tenant_id"].startswith(f"t{seed}_")

    # Provenance the report cites: genuinely semantic provider, correct space.
    assert descriptor.is_semantic is True and descriptor.provider == "fastembed"
    from sqlalchemy import select

    from app.memory_claims.enums import AssertionState
    from app.memory_claims.models import MemoryClaimAssertion

    with sm() as db:
        sample = db.scalars(
            select(MemoryClaimAssertion)
            .where(MemoryClaimAssertion.effective_state == AssertionState.ACTIVE.value)
            .limit(5)
        ).all()
        assert sample
        for a in sample:
            assert a.embedding is not None and len(a.embedding) == _DIM
            assert a.embedding_space_id == descriptor.space_id
