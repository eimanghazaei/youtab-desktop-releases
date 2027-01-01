"""Real-PostgreSQL proof of atomic worker finalization (ADR-0068 §5.5).

Runs the full extraction worker against a migrated PostgreSQL schema (real FKs,
CHECK constraints and the partial unique index), proving the multi-table
finalization commits atomically and that an exception before commit leaves no
partial rows. Isolation/RLS is proven separately in
test_0117_memory_claims_rls_pg; this runs as the schema owner to exercise the
transaction, not the row filter.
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
_SPEC = importlib.util.spec_from_file_location("_migration_0117_worker_pg", _MIGRATION_PATH)
assert _SPEC is not None and _SPEC.loader is not None
MIGRATION = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MIGRATION)

_TABLES_REVERSED = [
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
def pg_factory():
    engine = sa.create_engine(_URL)
    maintenance = "youtab_memory_maintenance"
    with engine.begin() as conn:
        if not conn.scalar(sa.text("SELECT 1 FROM pg_roles WHERE rolname=:n"), {"n": maintenance}):
            conn.exec_driver_sql(f'CREATE ROLE "{maintenance}" NOLOGIN NOSUPERUSER NOBYPASSRLS')
        context = MigrationContext.configure(conn)
        previous = MIGRATION.op
        MIGRATION.op = Operations(context)
        try:
            MIGRATION.upgrade()
        finally:
            MIGRATION.op = previous
    factory = sessionmaker(bind=engine, class_=Session, expire_on_commit=False)
    try:
        yield factory
    finally:
        with engine.begin() as conn:
            for table in _TABLES_REVERSED:
                conn.exec_driver_sql(f"DROP TABLE IF EXISTS {table} CASCADE")
        engine.dispose()


def _seed_and_run(pg_factory, extractor):
    from app.memory_claims.enums import JobState
    from app.memory_claims.extraction.worker import ExtractionWorker
    from app.memory_claims.models import MemoryClaimExtractionJob
    from app.memory_claims.fingerprint import source_content_hash

    from _fakes import FakeLoader, SOURCE

    with pg_factory() as db:
        job = MemoryClaimExtractionJob(
            job_id=uuid.uuid4().hex,
            tenant_id="t1",
            user_id="u1",
            memory_domain="simorgh",
            source_memory_id="m1",
            source_kind="episodic",
            source_generation=1,
            source_content_hash=source_content_hash(SOURCE),
            purpose="p",
            eligibility_policy_generation=1,
            schema_generation=1,
            idempotency_key=uuid.uuid4().hex,
            state=JobState.QUEUED.value,
            max_attempts=3,
        )
        db.add(job)
        db.commit()
    worker = ExtractionWorker(
        pg_factory, extractor=extractor, source_loader=FakeLoader(SOURCE), worker_id="wpg"
    )
    return worker.run_once()


def test_worker_finalizes_atomically_on_postgres(pg_factory):
    from app.memory_claims.enums import AssertionState, JobState
    from app.memory_claims.models import (
        MemoryClaimAssertion,
        MemoryClaimAuthorityDecision,
        MemoryClaimDerivation,
        MemoryClaimProjectionOutbox,
    )

    from _fakes import FakeExtractor, candidates, grounded

    outcome = _seed_and_run(
        pg_factory,
        FakeExtractor(
            candidates(
                grounded("user", "prefers", "dark mode", "The user prefers dark mode"),
                grounded(
                    "user",
                    "works_in",
                    "Berlin office",
                    "the user works in the Berlin office",
                    object_type="entity",
                ),
            )
        ),
    )
    assert outcome.state == JobState.COMPLETED.value
    assert outcome.assertions_created == 2
    with pg_factory() as db:
        from sqlalchemy import func, select

        assertions = db.scalars(select(MemoryClaimAssertion)).all()
        assert len(assertions) == 2
        assert all(a.effective_state == AssertionState.ACTIVE.value for a in assertions)
        # The multi-table result set all committed together.
        assert db.scalar(select(func.count()).select_from(MemoryClaimDerivation)) == 2
        assert db.scalar(select(func.count()).select_from(MemoryClaimAuthorityDecision)) == 2
        assert db.scalar(select(func.count()).select_from(MemoryClaimProjectionOutbox)) == 2


def test_finalization_exception_leaves_no_partial_rows(pg_factory):
    from app.memory_claims.models import MemoryClaimAssertion

    from _fakes import FakeExtractor, candidates, grounded

    class _BoomExtractor(FakeExtractor):
        pass

    extractor = _BoomExtractor(
        candidates(
            grounded("user", "prefers", "dark mode", "The user prefers dark mode"),
        )
    )
    # Force a failure inside finalization after some work by monkeypatching the
    # supersession apply to raise; the enclosing transaction must roll back whole.
    import app.memory_claims.extraction.worker as worker_mod

    original = worker_mod.apply_activation

    def _boom(*a, **k):
        raise RuntimeError("injected mid-finalization failure")

    worker_mod.apply_activation = _boom
    try:
        with pytest.raises(RuntimeError, match="injected"):
            _seed_and_run(pg_factory, extractor)
    finally:
        worker_mod.apply_activation = original

    with pg_factory() as db:
        from sqlalchemy import func, select

        # Nothing partial: no assertion rows survived the rolled-back finalize.
        assert db.scalar(select(func.count()).select_from(MemoryClaimAssertion)) == 0
