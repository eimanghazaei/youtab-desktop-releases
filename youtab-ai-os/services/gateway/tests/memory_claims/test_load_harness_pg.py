"""Executes the disposable load harness on real PostgreSQL (ADR-0068 §5.11).

Runs the real write hook + real extraction worker (deterministic Engine) under a
burst offer, and asserts the harness measures the full metric list with honest
MEASURED/ASSUMED/NOT_MEASURED labels, converges (every offered job terminal), and
proves zero generative calls on the write path. The harness refuses a
non-disposable database (production guard).

Fails closed: skips (or, with YOUTAB_REQUIRE_MEMORY_CLAIMS_PG=1, fails) when no
disposable PostgreSQL is configured.
"""

from __future__ import annotations

import importlib.util
import os
import uuid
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
_SPEC = importlib.util.spec_from_file_location("_migration_0117_load", _MIGRATION_PATH)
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

from app.memory_claims.load_harness import assert_disposable, run_load_harness
from app.memory_claims.scope import ClaimScope

from _fakes import SOURCE, FakeExtractor, FakeLoader, candidates, grounded

_REQUIRED_METRICS = {
    "arrival_rate",
    "write_latency_p50_ms",
    "write_latency_p95_ms",
    "write_latency_p99_ms",
    "service_time_p50_ms",
    "service_time_p95_ms",
    "service_time_p99_ms",
    "backlog_peak",
    "drain_seconds",
    "convergence",
    "utilization",
    "write_path_generative_calls",
    "cost_usd",
    "burst_headroom",
}
_VALID_STATUS = {"MEASURED", "ASSUMED", "NOT_MEASURED"}


@pytest.fixture()
def factory(monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", "1")
    # High inflight ceiling so a burst of offers is not throttled by backpressure.
    monkeypatch.setenv("MEMORY_CLAIMS_PER_TENANT_INFLIGHT", "100000")
    engine = sa.create_engine(_URL)
    with engine.begin() as conn:
        if not conn.scalar(
            sa.text("SELECT 1 FROM pg_roles WHERE rolname='youtab_memory_maintenance'")
        ):
            conn.exec_driver_sql(
                'CREATE ROLE "youtab_memory_maintenance" NOLOGIN NOSUPERUSER NOBYPASSRLS'
            )
        ctx = MigrationContext.configure(conn)
        prev = MIGRATION.op
        MIGRATION.op = Operations(ctx)
        try:
            MIGRATION.upgrade()
        finally:
            MIGRATION.op = prev
    sm = sessionmaker(bind=engine, class_=Session, expire_on_commit=False)
    try:
        yield sm
    finally:
        with engine.begin() as conn:
            for t in _CLAIM_TABLES_REVERSED:
                conn.exec_driver_sql(f"DROP TABLE IF EXISTS {t} CASCADE")
        engine.dispose()


def _extractor():
    return FakeExtractor(
        candidates(
            grounded("user", "prefers", "dark mode", "The user prefers dark mode"),
        )
    )


def test_harness_measures_full_metric_list_and_converges(factory):
    scope = ClaimScope(tenant_id="loadtest", user_id="u1")
    report = run_load_harness(
        factory,
        extractor=_extractor(),
        source_loader=FakeLoader(SOURCE),
        content=SOURCE,
        sources=60,
        scope=scope,
    )
    assert report.enqueued == 60
    assert report.completed == 60
    assert report.convergent is True
    # The write path never calls an Engine.
    assert report.write_path_generative_calls == 0
    # Every offered source produced exactly one deterministic Engine call.
    assert report.extraction_engine_calls == 60

    names = {m.name for m in report.metrics}
    assert _REQUIRED_METRICS <= names, f"missing metrics: {_REQUIRED_METRICS - names}"
    for m in report.metrics:
        assert m.status in _VALID_STATUS, f"{m.name} has invalid status {m.status}"
    # Honesty: real-Engine service time and cost are NOT_MEASURED (fake Engine).
    by_name = {m.name: m for m in report.metrics}
    assert by_name["real_engine_service_time"].status == "NOT_MEASURED"
    assert by_name["cost_usd"].status == "NOT_MEASURED"
    assert by_name["burst_headroom"].status == "NOT_MEASURED"
    # Measured numbers are present and sane.
    assert by_name["arrival_rate"].value is not None and by_name["arrival_rate"].value > 0
    assert by_name["drain_seconds"].value is not None
    assert by_name["convergence"].value == 1


def test_harness_refuses_a_non_disposable_database():
    # A factory whose database is not marked disposable must be refused.
    engine = sa.create_engine("postgresql://x:y@db.prod.internal:5432/youtab_ai")
    sm = sessionmaker(bind=engine, class_=Session)
    with pytest.raises(RuntimeError, match="not marked disposable|non-local host"):
        assert_disposable(sm)
