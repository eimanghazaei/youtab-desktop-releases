"""Multi-worker reliability campaign on real PostgreSQL (ADR-0068 §5.11; Owner
correction 6).

Runs THREE fixed-seed campaigns, each offering >200 source writes across multiple
tenants and draining the pipeline with POOLS of the real extraction, embedding,
projection and erasure workers concurrently, under injected Engine outage, sink
outage, worker-crash/lease-expiry, reordered projection delivery and mid-flight
erasure. Each campaign must satisfy every concurrency invariant: exact
convergence, exactly-once (no duplicate/resurrected claim), no cross-tenant
leakage, erased sources fully removed, and no per-tenant starvation. Metrics are
printed for the evidence report (labelled MEASURED/ASSUMED/NOT_MEASURED).

Fails closed: skips (or, with YOUTAB_REQUIRE_MEMORY_CLAIMS_PG=1, fails) when no
disposable PostgreSQL is configured.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.orm import Session, sessionmaker

_REQUIRED = os.environ.get("YOUTAB_REQUIRE_MEMORY_CLAIMS_PG") == "1"
_URL = os.environ.get("MEMORY_CLAIMS_TEST_DATABASE_URL") or os.environ.get("TEST_DATABASE_URL", "")
if not _URL.startswith("postgresql"):
    if _REQUIRED:  # pragma: no cover
        raise RuntimeError("YOUTAB_REQUIRE_MEMORY_CLAIMS_PG=1 but no PostgreSQL DSN")
    pytestmark = pytest.mark.skip(reason="no disposable PostgreSQL configured")

_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0117_memory_claims.py"
)
_SPEC = importlib.util.spec_from_file_location("_migration_0117_campaign", _MIGRATION_PATH)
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


@pytest.fixture()
def pg(monkeypatch):
    for flag in ("EXTRACTION", "PROJECTION", "RECALL", "ERASURE"):
        monkeypatch.setenv(f"MEMORY_CLAIMS_{flag}_ENABLED", "1")
    # A short lease so a crashed worker's stranded job is promptly reclaimable.
    monkeypatch.setenv("MEMORY_CLAIMS_LEASE_SECONDS", "2")
    # A pool large enough for the concurrent worker threads.
    engine = sa.create_engine(_URL, pool_size=24, max_overflow=8, pool_timeout=30)
    with engine.begin() as conn:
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
    sm = sessionmaker(bind=engine, class_=Session, expire_on_commit=False)
    try:
        yield engine, sm
    finally:
        with engine.begin() as conn:
            for t in _CLAIM_TABLES_REVERSED:
                conn.exec_driver_sql(f"DROP TABLE IF EXISTS {t} CASCADE")
        engine.dispose()


def test_three_fixed_seed_campaigns_hold_every_invariant(pg, capsys):
    from app.memory_claims.campaign import run_multiworker_campaign

    engine, sm = pg
    seeds = [101, 202, 303]  # published, reproducible
    # 300 sources > per-tenant in-flight ceiling (64) across 3 tenants, so a large
    # share is enqueued DEFERRED under backpressure and MUST be promoted by the
    # reconciler and completed — otherwise the run cannot converge (blocker 1). It
    # also leaves >=200 COMPLETED operations per stage after the erasure workload.
    for seed in seeds:
        report = run_multiworker_campaign(engine, sm, seed=seed, sources=300, tenants=3)
        # Reset the claim tables between campaigns so seeds are independent.
        with engine.begin() as conn:
            for t in _CLAIM_TABLES_REVERSED:
                conn.exec_driver_sql(f"TRUNCATE {t} CASCADE")
        with capsys.disabled():
            print(f"\n--- campaign seed={seed} ---")
            print("invariants:", json.dumps(report.invariants))
            print("counters:", json.dumps(report.counters))
            for m in report.metrics:
                if m["value"] is not None:
                    print(f"  {m['name']}={m['value']} {m['unit']} [{m['status']}]")
        assert all(report.invariants.values()), (seed, report.invariants)
        c = report.counters
        # >=200 COMPLETED operations per stage (durable counts, not poll/attempt
        # tallies) — the Owner's blocker-5 threshold for the deterministic campaign.
        assert c["accepted_enqueued"] >= 200, c
        assert c["extraction_completed"] >= 200, c
        assert c["embedding_completed"] >= 200, c
        assert c["projection_delivered"] >= 200, c
        # DEFERRED was exercised (backpressure) AND fully drained (reconciler).
        assert c["reconcile_poll_successes"] > 0, c
        assert c["deferred_outstanding"] == 0, c
        # Faults were injected AND recovered: crashed jobs reclaimed, and the Engine
        # outage forced retries that still converged.
        assert c["crashed_jobs_injected"] > 0
        assert c["retried_jobs"] > 0, c
