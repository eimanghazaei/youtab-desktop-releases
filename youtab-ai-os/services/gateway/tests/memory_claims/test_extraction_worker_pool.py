"""Supervised worker-pool wiring, reconciler stage and fail-closed readiness.

Production-evidence corrections:

* blocker 1 — the DEFERRED->QUEUED reconciler is a first-class stage in the
  deployed pool, so a source deferred under backpressure is always promoted;
  ``DEFERRED`` is never a terminal resting state.
* blocker 2 — the pool runs each stage on its own threads (fair, bounded
  concurrency) and drains promptly; readiness is *earned* by a preflight, not
  touched unconditionally.
* blocker 3 — preflight fails closed when a semantic embedding provider is
  required but the active engine is non-semantic (hash), so a hash-only worker
  never reports healthy.

These are SQLite-fast structural/behavioural proofs; the multi-worker,
multi-reconciler, crash/restart guarantees are proven on real PostgreSQL in the
``*_pg.py`` campaigns.
"""

from __future__ import annotations

import threading
import time

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from app.memory.config import reset_memory_config
from app.memory.embedding.registry import reset_active_engine
from app.memory_claims import config, extraction_worker
from app.memory_claims.embedding import NonSemanticEmbeddingError
from app.memory_claims.enums import JobState
from app.memory_claims.extraction_worker import (
    WorkerPreflightError,
    preflight,
    run_pool,
)
from app.memory_claims.fingerprint import source_content_hash
from app.memory_claims.models import CLAIM_TABLES, MemoryClaimExtractionJob

from _fakes import SOURCE


def _reset_embedding_env() -> None:
    """Drop the cached memory config *and* active engine so a provider env change
    (set via monkeypatch) is actually re-read."""

    reset_memory_config()
    reset_active_engine()


@pytest.fixture
def pool_factory(tmp_path):
    """A file-backed SQLite factory whose connections are safe across threads.

    The shared-in-memory ``StaticPool`` used by the single-threaded fixtures gives
    every thread the SAME connection, which segfaults under a real thread pool.
    ``NullPool`` over a file opens a fresh connection per checkout, so each pool
    thread gets its own; a busy timeout absorbs SQLite's write serialization.
    """

    url = f"sqlite:///{tmp_path / 'claims.db'}"
    engine = sa.create_engine(
        url,
        connect_args={"check_same_thread": False, "timeout": 30},
        poolclass=NullPool,
    )
    for table in CLAIM_TABLES:
        table.create(engine, checkfirst=False)
    return sessionmaker(bind=engine, class_=Session, expire_on_commit=False)


def _seed_deferred_job(session, *, source_id="d1") -> str:
    """A durable DEFERRED extraction job (an eligible source deferred earlier)."""

    job = MemoryClaimExtractionJob(
        tenant_id="t1",
        user_id="u1",
        workspace_id=None,
        agent_id=None,
        memory_domain="simorgh",
        source_memory_id=source_id,
        source_kind="episodic",
        source_generation=1,
        source_content_hash=source_content_hash(SOURCE),
        purpose="memory_claim_extraction",
        eligibility_policy_generation=1,
        schema_generation=1,
        idempotency_key=f"k-{source_id}",
        state=JobState.DEFERRED.value,
        max_attempts=3,
    )
    session.add(job)
    session.commit()
    return job.job_id


def _single_topology() -> config.WorkerTopology:
    return config.WorkerTopology(extraction=1, embedding=1, projection=1, erasure=1, reconcile=1)


def test_build_stages_wires_the_reconciler(claims_session_factory):
    """blocker 1: the deployed pool includes a reconcile stage (not just the class)."""

    stages = extraction_worker._build_stages(
        claims_session_factory,
        topology=_single_topology(),
        sink=None,
        projection_batch=8,
    )
    names = {stage.name for stage in stages}
    assert "reconcile" in names, "the DEFERRED->QUEUED reconciler must be a pool stage"
    assert {"extraction", "embedding", "erasure"} <= names


def test_pool_reconciler_promotes_deferred_to_queued(monkeypatch, pool_factory):
    """A DEFERRED job is promoted to QUEUED by the reconcile stage inside run_pool.

    The extraction stage is stubbed to a no-op so the promotion is observable
    (otherwise extraction would immediately claim the freshly-QUEUED job). This
    proves the reconciler is actually wired into the deployed loop (blocker 1).
    """

    class _NoopExtractor:
        def __init__(self, *args, **kwargs):
            pass

        def run_once(self):
            return None

    monkeypatch.setattr("app.memory_claims.extraction.worker.ExtractionWorker", _NoopExtractor)
    monkeypatch.setenv("MEMORY_CLAIMS_WORKER_ENABLED", "1")

    with pool_factory() as seed_db:
        job_id = _seed_deferred_job(seed_db)

    stop = threading.Event()
    threads = run_pool(
        pool_factory,
        stop=stop,
        topology=_single_topology(),
        sink=None,
        poll_seconds=0.02,
    )
    try:
        deadline = time.time() + 5.0
        state = None
        while time.time() < deadline:
            with pool_factory() as db:
                state = db.get(MemoryClaimExtractionJob, job_id).state
            if state == JobState.QUEUED.value:
                break
            time.sleep(0.02)
        assert state == JobState.QUEUED.value, f"deferred job was not promoted (state={state})"
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=2.0)
        assert not any(t.is_alive() for t in threads), "pool did not drain on stop"


def test_pool_drains_promptly_on_stop(pool_factory):
    """Every stage thread exits soon after the stop Event is set (blocker 2 drain)."""

    stop = threading.Event()
    threads = run_pool(
        pool_factory,
        stop=stop,
        topology=config.WorkerTopology(
            extraction=2, embedding=2, projection=2, erasure=2, reconcile=1
        ),
        sink=None,
        poll_seconds=0.05,
    )
    stop.set()
    for thread in threads:
        thread.join(timeout=3.0)
    assert not any(t.is_alive() for t in threads)


def test_preflight_fails_closed_on_hash_when_required(monkeypatch, claims_session_factory):
    """blocker 3: a required semantic provider that resolves to hash blocks readiness."""

    monkeypatch.setenv("MEMORY_CLAIMS_WORKER_ENABLED", "1")
    monkeypatch.setenv("MEMORY_CLAIMS_REQUIRE_SEMANTIC_EMBEDDING", "1")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "hash")
    _reset_embedding_env()
    try:
        with pytest.raises(NonSemanticEmbeddingError):
            preflight(claims_session_factory)
    finally:
        _reset_embedding_env()


def test_preflight_passes_with_a_semantic_engine(monkeypatch, claims_session_factory):
    """A genuinely semantic engine (deterministic) passes preflight (no download)."""

    monkeypatch.setenv("MEMORY_CLAIMS_WORKER_ENABLED", "1")
    monkeypatch.setenv("MEMORY_CLAIMS_REQUIRE_SEMANTIC_EMBEDDING", "1")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "deterministic")
    monkeypatch.delenv("MEMORY_CLAIMS_PROJECTION_ENABLED", raising=False)
    _reset_embedding_env()
    try:
        sink = preflight(claims_session_factory)
        assert sink is None  # projection off -> no sink required
    finally:
        _reset_embedding_env()


def test_preflight_requires_qdrant_sink_when_projection_enabled(
    monkeypatch, claims_session_factory
):
    """blocker 2: projection on + no usable sink is a readiness failure, not a skip."""

    monkeypatch.setenv("MEMORY_CLAIMS_WORKER_ENABLED", "1")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "deterministic")
    monkeypatch.setenv("MEMORY_CLAIMS_PROJECTION_ENABLED", "1")
    monkeypatch.setattr(extraction_worker, "_projection_sink", lambda: None)
    _reset_embedding_env()
    try:
        with pytest.raises(WorkerPreflightError):
            preflight(claims_session_factory)
    finally:
        _reset_embedding_env()
        extraction_worker._projection_sink_cache.clear()
