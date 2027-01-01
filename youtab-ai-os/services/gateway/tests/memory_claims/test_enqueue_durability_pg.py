"""Real-PostgreSQL proofs that an eligible source always ends in one durable,
queryable extraction outcome (ADR-0068 atomic source/job/audit contract; Owner
correction 3).

The write hook runs inside the caller's source-write transaction. Before this
correction an unexpected enqueue fault was swallowed into a bare log line, so an
*eligible* source could commit with no extraction job and no durable record. These
tests prove the corrected contract on real PostgreSQL:

* a QUEUED job on the normal path;
* a durable DEFERRED job (a queryable repair intent) under backpressure or a
  transient enqueue fault, promoted to QUEUED by the reconciler when capacity
  returns;
* atomicity — source and job commit together, so a crash before commit leaves
  neither (never an orphan source);
* idempotency — a duplicate/replay/concurrent writer converges on exactly one job;
* fail-visible abort — when not even the durable repair intent can be written, the
  enqueue raises so the source write aborts rather than dropping the source.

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
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.memory_claims import write_hook
from app.memory_claims.enums import ErrorClass, JobState
from app.memory_claims.models import MemoryClaimExtractionJob
from app.memory_claims.reconcile import ClaimEnqueueReconciler
from app.memory_claims.scope import ClaimScope

_REQUIRED = os.environ.get("YOUTAB_REQUIRE_MEMORY_CLAIMS_PG") == "1"
_URL = os.environ.get("MEMORY_CLAIMS_TEST_DATABASE_URL") or os.environ.get("TEST_DATABASE_URL", "")
if not _URL.startswith("postgresql"):
    if _REQUIRED:  # pragma: no cover
        raise RuntimeError("YOUTAB_REQUIRE_MEMORY_CLAIMS_PG=1 but no PostgreSQL DSN")
    pytestmark = pytest.mark.skip(reason="no disposable PostgreSQL configured")

_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0117_memory_claims.py"
)
_SPEC = importlib.util.spec_from_file_location("_migration_0117_durability", _MIGRATION_PATH)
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

_SCOPE = ClaimScope(tenant_id="t1", user_id="u1")
_CONTENT = "The user prefers dark mode and uses Slack every day at work."
_KIND = "episodic"
_ORIGIN = "user"


@pytest.fixture()
def factory(monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_EXTRACTION_ENABLED", "1")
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
        # A stand-in for the canonical source-memory row, so we can prove the
        # source and the extraction job commit (or roll back) atomically.
        conn.exec_driver_sql(
            "CREATE TABLE claim_src_probe (id text PRIMARY KEY, tenant_id text NOT NULL)"
        )
    sm = sessionmaker(bind=engine, class_=Session, expire_on_commit=False)
    try:
        yield sm
    finally:
        with engine.begin() as conn:
            conn.exec_driver_sql("DROP TABLE IF EXISTS claim_src_probe CASCADE")
            for t in _CLAIM_TABLES_REVERSED:
                conn.exec_driver_sql(f"DROP TABLE IF EXISTS {t} CASCADE")
        engine.dispose()


def _enqueue(db, *, source_id: str, content: str = _CONTENT):
    return write_hook.enqueue_extraction_if_eligible(
        db,
        scope=_SCOPE,
        source_memory_id=source_id,
        source_kind=_KIND,
        source_origin=_ORIGIN,
        content=content,
    )


def _jobs(sm, source_id: str) -> list[MemoryClaimExtractionJob]:
    with sm() as db:
        return list(
            db.scalars(
                select(MemoryClaimExtractionJob).where(
                    MemoryClaimExtractionJob.tenant_id == "t1",
                    MemoryClaimExtractionJob.source_memory_id == source_id,
                )
            )
        )


def _seed_inflight(sm, n: int) -> None:
    """Create ``n`` QUEUED jobs so the tenant is at/over its backpressure limit."""
    with sm() as db:
        for _ in range(n):
            db.add(
                MemoryClaimExtractionJob(
                    tenant_id="t1",
                    user_id="u1",
                    memory_domain="simorgh",
                    source_memory_id=f"filler-{uuid.uuid4().hex}",
                    source_kind="episodic",
                    source_generation=1,
                    source_content_hash="h",
                    purpose="p",
                    eligibility_policy_generation=1,
                    schema_generation=1,
                    idempotency_key=uuid.uuid4().hex,
                    state=JobState.QUEUED.value,
                )
            )
        db.commit()


def _flaky_builder(*, fail_states: set[str]):
    """A drop-in for write_hook._build_extraction_job that raises when building a
    job in one of ``fail_states`` (simulating a transient insert fault), else
    builds a real row. Patches only the construction seam, never the query."""

    def _factory(**kw):
        if kw.get("state") in fail_states:
            raise RuntimeError(f"simulated transient enqueue fault for state={kw.get('state')}")
        return MemoryClaimExtractionJob(**kw)

    return _factory


# 1 + 2 -------------------------------------------------------------------------


def test_unexpected_queued_fault_records_a_durable_deferred_job(factory, monkeypatch):
    """(1) unexpected exception + (2) savepoint failure: the QUEUED insert faults,
    its SAVEPOINT rolls back, the enclosing source write still commits, and the
    eligible source ends with a durable DEFERRED repair intent — never a silent
    drop."""
    sm = factory
    monkeypatch.setattr(
        write_hook, "_build_extraction_job", _flaky_builder(fail_states={JobState.QUEUED.value})
    )
    with sm() as db:
        db.execute(text("INSERT INTO claim_src_probe (id, tenant_id) VALUES ('s1','t1')"))
        job_id = _enqueue(db, source_id="s1")
        db.commit()  # the enclosing source write is intact despite the savepoint fault
    assert job_id is not None
    jobs = _jobs(sm, "s1")
    assert len(jobs) == 1
    assert jobs[0].state == JobState.DEFERRED.value
    assert jobs[0].error_class == ErrorClass.TRANSIENT_DB.value
    assert jobs[0].last_error == "enqueue_error"
    # The source row and the durable job committed together.
    with sm() as db:
        assert db.scalar(text("SELECT count(*) FROM claim_src_probe WHERE id='s1'")) == 1


# 3 ----------------------------------------------------------------------------


def test_crash_before_commit_leaves_neither_source_nor_job(factory):
    """(3) A crash after the source insert but before commit: because the source
    and the job share one transaction, rolling back (the crash) leaves NEITHER —
    there is never an orphan source with no job."""
    sm = factory
    with sm() as db:
        db.execute(text("INSERT INTO claim_src_probe (id, tenant_id) VALUES ('s3','t1')"))
        _enqueue(db, source_id="s3")
        db.flush()
        # ... process crashes here, before commit.
        db.rollback()
    assert _jobs(sm, "s3") == []
    with sm() as db:
        assert db.scalar(text("SELECT count(*) FROM claim_src_probe WHERE id='s3'")) == 0

    # Companion: committing persists BOTH atomically.
    with sm() as db:
        db.execute(text("INSERT INTO claim_src_probe (id, tenant_id) VALUES ('s3b','t1')"))
        _enqueue(db, source_id="s3b")
        db.commit()
    assert len(_jobs(sm, "s3b")) == 1
    with sm() as db:
        assert db.scalar(text("SELECT count(*) FROM claim_src_probe WHERE id='s3b'")) == 1


# 4 + 7 ------------------------------------------------------------------------


def test_reconciler_promotes_deferred_to_exactly_one_queued_job(factory):
    """(4) reconciliation + (7) exactly one eligible job: a DEFERRED job is
    promoted to QUEUED by the reconciler, and re-running the reconciler does not
    create a second job."""
    sm = factory
    # A directly-seeded DEFERRED job (e.g. from a prior transient fault).
    with sm() as db:
        db.add(
            MemoryClaimExtractionJob(
                tenant_id="t1",
                user_id="u1",
                memory_domain="simorgh",
                source_memory_id="s4",
                source_kind="episodic",
                source_generation=1,
                source_content_hash="h",
                purpose="p",
                eligibility_policy_generation=1,
                schema_generation=1,
                idempotency_key=uuid.uuid4().hex,
                state=JobState.DEFERRED.value,
                last_error="enqueue_error",
                error_class=ErrorClass.TRANSIENT_DB.value,
            )
        )
        db.commit()

    reconciler = ClaimEnqueueReconciler(sm)
    assert reconciler.reconcile_once() is not None
    jobs = _jobs(sm, "s4")
    assert len(jobs) == 1 and jobs[0].state == JobState.QUEUED.value
    # Idempotent: nothing left to promote, and still exactly one job.
    assert reconciler.reconcile_once() is None
    assert len(_jobs(sm, "s4")) == 1


# 5 ----------------------------------------------------------------------------


def test_duplicate_enqueue_yields_exactly_one_job(factory):
    """(5) duplicate recovery: two enqueues of the same source (same content) — a
    retry or a concurrent writer — converge on exactly one job via the idempotency
    key."""
    sm = factory
    with sm() as db:
        first = _enqueue(db, source_id="s5")
        db.commit()
    with sm() as db:
        second = _enqueue(db, source_id="s5")
        db.commit()
    assert first is not None and second is None  # the duplicate is an idempotent no-op
    jobs = _jobs(sm, "s5")
    assert len(jobs) == 1 and jobs[0].state == JobState.QUEUED.value


def test_deferred_recovery_does_not_duplicate_an_existing_job(factory, monkeypatch):
    """(5) A transient DEFERRED fallback when a QUEUED job for the same source
    already exists is an idempotent no-op — never a second row."""
    sm = factory
    with sm() as db:
        _enqueue(db, source_id="s5b")  # creates the QUEUED job
        db.commit()
    # Now force the deferred path; the DEFERRED insert must hit the idempotency
    # constraint and be a no-op, leaving exactly one (QUEUED) job.
    monkeypatch.setattr(
        write_hook, "_build_extraction_job", _flaky_builder(fail_states={JobState.QUEUED.value})
    )
    with sm() as db:
        result = _enqueue(db, source_id="s5b")
        db.commit()
    assert result is None
    jobs = _jobs(sm, "s5b")
    assert len(jobs) == 1 and jobs[0].state == JobState.QUEUED.value


# 6 ----------------------------------------------------------------------------


def test_backpressure_defers_then_reconciler_recovers(factory, monkeypatch):
    """(6) backpressure recovery: at capacity, an eligible source is recorded as a
    durable DEFERRED job (not dropped); when in-flight work drains, the reconciler
    promotes it to QUEUED."""
    sm = factory
    monkeypatch.setenv("MEMORY_CLAIMS_PER_TENANT_INFLIGHT", "2")
    _seed_inflight(sm, 2)  # tenant now at the limit
    with sm() as db:
        job_id = _enqueue(db, source_id="s6")
        db.commit()
    assert job_id is not None
    jobs = _jobs(sm, "s6")
    assert len(jobs) == 1 and jobs[0].state == JobState.DEFERRED.value
    assert jobs[0].last_error == "backpressure"

    reconciler = ClaimEnqueueReconciler(sm)
    # Still at capacity: the reconciler keeps it DEFERRED (never dropped).
    reconciler.reconcile_once()
    assert _jobs(sm, "s6")[0].state == JobState.DEFERRED.value

    # Drain the in-flight work; now there is room.
    with sm() as db:
        for j in db.scalars(
            select(MemoryClaimExtractionJob).where(
                MemoryClaimExtractionJob.source_memory_id.like("filler-%")
            )
        ):
            j.state = JobState.COMPLETED.value
        db.commit()
    # Clear the backoff stamp so the deferred job is selectable now.
    with sm() as db:
        j = db.scalars(
            select(MemoryClaimExtractionJob).where(
                MemoryClaimExtractionJob.source_memory_id == "s6"
            )
        ).one()
        j.next_retry_at = None
        db.commit()
    assert reconciler.reconcile_once() is not None
    jobs = _jobs(sm, "s6")
    assert len(jobs) == 1 and jobs[0].state == JobState.QUEUED.value


# 8 ----------------------------------------------------------------------------


def test_unrepresentable_outcome_aborts_the_write(factory, monkeypatch):
    """(8) fail-visible terminal: when NOT even the durable DEFERRED repair intent
    can be written, the enqueue raises so the enclosing source write aborts — an
    eligible source is never committed with no durable outcome."""
    sm = factory
    monkeypatch.setattr(
        write_hook,
        "_build_extraction_job",
        _flaky_builder(fail_states={JobState.QUEUED.value, JobState.DEFERRED.value}),
    )
    with sm() as db:
        db.execute(text("INSERT INTO claim_src_probe (id, tenant_id) VALUES ('s8','t1')"))
        with pytest.raises(RuntimeError):
            _enqueue(db, source_id="s8")
        db.rollback()  # the caller aborts on the raise
    # Neither the source nor any job was committed — the write failed closed.
    assert _jobs(sm, "s8") == []
    with sm() as db:
        assert db.scalar(text("SELECT count(*) FROM claim_src_probe WHERE id='s8'")) == 0


def test_eligibility_gate_bug_aborts_rather_than_dropping(factory, monkeypatch):
    """A bug in the pure eligibility gate cannot be recovered into a durable job,
    so it fails closed (raises) rather than silently dropping an authorized
    source."""
    sm = factory

    def _boom(**_):
        raise RuntimeError("simulated eligibility bug")

    monkeypatch.setattr(write_hook, "evaluate_eligibility", _boom)
    with sm() as db:
        with pytest.raises(RuntimeError):
            _enqueue(db, source_id="s9")
        db.rollback()
    assert _jobs(sm, "s9") == []


def _seed_deferred(sm, n: int, *, tenant: str = "t1") -> list[str]:
    """Seed ``n`` durable DEFERRED extraction jobs (repair intents awaiting promotion)."""
    ids: list[str] = []
    with sm() as db:
        for _ in range(n):
            job = MemoryClaimExtractionJob(
                tenant_id=tenant,
                user_id="u1",
                memory_domain="simorgh",
                source_memory_id=f"def-{uuid.uuid4().hex}",
                source_kind="episodic",
                source_generation=1,
                source_content_hash="h",
                purpose="p",
                eligibility_policy_generation=1,
                schema_generation=1,
                idempotency_key=uuid.uuid4().hex,
                state=JobState.DEFERRED.value,
                max_attempts=5,
            )
            db.add(job)
            db.flush()
            ids.append(job.job_id)
        db.commit()
    return ids


def _state_counts(sm) -> dict[str, int]:
    with sm() as db:
        rows = db.execute(
            select(MemoryClaimExtractionJob.state, func.count()).group_by(
                MemoryClaimExtractionJob.state
            )
        ).all()
    return {state: int(count) for state, count in rows}


def test_concurrent_reconcilers_promote_every_deferred_job_exactly_once(factory, monkeypatch):
    """Multiple reconcilers draining the same DEFERRED backlog on real PostgreSQL
    promote every job to exactly one QUEUED job — no double-promote, no lost job
    (FOR UPDATE SKIP LOCKED). Capacity is unbounded here so every eligible DEFERRED
    job is promoted (blocker 1: DEFERRED is never a terminal resting state)."""

    import threading
    import time

    monkeypatch.setenv("MEMORY_CLAIMS_PER_TENANT_INFLIGHT", "1000000")
    sm = factory
    n = 60
    _seed_deferred(sm, n)

    promotions: list[int] = []

    def drain():
        reconciler = ClaimEnqueueReconciler(sm)
        promoted = 0
        misses = 0
        while True:
            jid = reconciler.reconcile_once()
            if jid is None:
                misses += 1
                # A None may be a transient SKIP LOCKED miss while a peer holds the
                # row; only give up after several consecutive empties.
                if misses >= 5:
                    break
                time.sleep(0.01)
                continue
            misses = 0
            promoted += 1
        promotions.append(promoted)

    threads = [threading.Thread(target=drain, name=f"recon-{i}") for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    counts = _state_counts(sm)
    assert counts.get(JobState.QUEUED.value, 0) == n, counts
    assert counts.get(JobState.DEFERRED.value, 0) == 0, counts
    # Total promotions across all reconcilers equals n: each job promoted once.
    assert sum(promotions) == n, promotions


def test_reconciler_crash_then_restart_completes_remaining_deferred(factory, monkeypatch):
    """A reconciler that crashes mid-drain leaves the un-promoted jobs durably
    DEFERRED (a queryable repair intent); a restarted reconciler completes them, so
    no eligible source is stranded by a crash (blocker 1: crash/restart)."""

    monkeypatch.setenv("MEMORY_CLAIMS_PER_TENANT_INFLIGHT", "1000000")
    sm = factory
    n = 20
    _seed_deferred(sm, n)

    # 'Crash': the first reconciler promotes only half, then the process dies.
    crashed = ClaimEnqueueReconciler(sm)
    for _ in range(n // 2):
        assert crashed.reconcile_once() is not None
    mid = _state_counts(sm)
    assert mid.get(JobState.QUEUED.value, 0) == n // 2, mid
    # The crash left the remainder durably DEFERRED — not lost, not terminal.
    assert mid.get(JobState.DEFERRED.value, 0) == n - n // 2, mid

    # 'Restart': a fresh reconciler drains the surviving repair intents.
    restarted = ClaimEnqueueReconciler(sm)
    while restarted.reconcile_once() is not None:
        pass
    final = _state_counts(sm)
    assert final.get(JobState.QUEUED.value, 0) == n, final
    assert final.get(JobState.DEFERRED.value, 0) == 0, final
