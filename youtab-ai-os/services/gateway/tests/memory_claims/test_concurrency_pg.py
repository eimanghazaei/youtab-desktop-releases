"""Real-PostgreSQL concurrency proofs for the claim runtime (ADR-0068 §5.4/5.5).

Erasure and source invalidation must win every race against embedding completion
and extraction finalization. These interleave real transactions on real
PostgreSQL — the erasure/modification is committed *mid-flight* from a separate
session (inside the embedder/extractor callback), exactly reproducing the window
between an unlocked read and a later write.

The source races use a controlled ``claim_src_probe`` table driven through the
injected source loader; the loader takes the identical ``FOR SHARE`` lock the
production ``DefaultSourceLoader`` takes on ``memory_episodic``, so the
serialization mechanism under test is the real one.

Fails closed: skips (or, with YOUTAB_REQUIRE_MEMORY_CLAIMS_PG=1, fails) when no
disposable PostgreSQL is configured.
"""

from __future__ import annotations

import importlib.util
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import func, select, text, update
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
_SPEC = importlib.util.spec_from_file_location("_migration_0117_concurrency", _MIGRATION_PATH)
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


def _now():
    return datetime.now(timezone.utc)


@pytest.fixture()
def factory():
    engine = sa.create_engine(_URL)
    maintenance = "youtab_memory_maintenance"
    with engine.begin() as conn:
        if not conn.scalar(sa.text("SELECT 1 FROM pg_roles WHERE rolname=:n"), {"n": maintenance}):
            conn.exec_driver_sql(f'CREATE ROLE "{maintenance}" NOLOGIN NOSUPERUSER NOBYPASSRLS')
        ctx = MigrationContext.configure(conn)
        prev = MIGRATION.op
        MIGRATION.op = Operations(ctx)
        try:
            MIGRATION.upgrade()
        finally:
            MIGRATION.op = prev
        conn.exec_driver_sql(
            "CREATE TABLE claim_src_probe (id text PRIMARY KEY, tenant_id text NOT NULL, "
            "user_id text, content text NOT NULL, content_hash text NOT NULL, "
            "erased boolean NOT NULL DEFAULT false)"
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


class _ProbeLoader:
    """Reads the controlled probe row with the SAME FOR SHARE lock the production
    DefaultSourceLoader takes on memory_episodic."""

    def load(self, session, *, scope, source_memory_id, lock=False):
        from app.memory_claims.extraction.worker import SourceRecord

        suffix = " FOR SHARE" if lock else ""
        row = session.execute(
            text(
                "SELECT content, content_hash, erased FROM claim_src_probe "
                "WHERE id = :i AND tenant_id = :t" + suffix
            ),
            {"i": source_memory_id, "t": scope.tenant_id},
        ).first()
        if row is None:
            return SourceRecord(False, False, None, "", 1)
        return SourceRecord(True, bool(row.erased), row.content, row.content_hash, 1)


# --- seeding -------------------------------------------------------------------


def _seed_assertion_and_embed_job(sm):
    from app.memory_claims.enums import AssertionState, JobState
    from app.memory_claims.models import (
        MemoryClaimAssertion,
        MemoryClaimEmbeddingJob,
        MemoryClaimExtractionJob,
    )

    aid, jid, ejid = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex
    with sm() as db:
        db.add(
            MemoryClaimExtractionJob(
                job_id=jid,
                tenant_id="t1",
                memory_domain="simorgh",
                source_memory_id="m1",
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
                tenant_id="t1",
                memory_domain="simorgh",
                job_id=jid,
                source_memory_id="m1",
                source_generation=1,
                source_content_hash="h",
                fingerprint="fp1",
                slot_fingerprint="slot1",
                subject="user",
                predicate="uses",
                object_type="entity",
                object_value="Slack",
                polarity="positive",
                qualifiers={},
                trust_source="ai_inferred",
                effective_state=AssertionState.ACTIVE.value,
            )
        )
        db.flush()
        db.add(
            MemoryClaimEmbeddingJob(
                embed_job_id=ejid,
                tenant_id="t1",
                memory_domain="simorgh",
                assertion_id=aid,
                source_content_hash="h",
                source_generation=1,
                state=JobState.QUEUED.value,
            )
        )
        db.commit()
    return aid, ejid


def _seed_source_and_job(sm, *, content="the user works in the Berlin office in 2025"):
    from app.memory_claims.enums import JobState
    from app.memory_claims.fingerprint import source_content_hash
    from app.memory_claims.models import MemoryClaimExtractionJob

    sid, jid = uuid.uuid4().hex, uuid.uuid4().hex
    chash = source_content_hash(content)
    with sm() as db:
        db.execute(
            text(
                "INSERT INTO claim_src_probe (id, tenant_id, user_id, content, content_hash) "
                "VALUES (:i, 't1', 'u1', :c, :h)"
            ),
            {"i": sid, "c": content, "h": chash},
        )
        db.add(
            MemoryClaimExtractionJob(
                job_id=jid,
                tenant_id="t1",
                user_id="u1",
                memory_domain="simorgh",
                source_memory_id=sid,
                source_kind="episodic",
                source_generation=1,
                source_content_hash=chash,
                purpose="p",
                eligibility_policy_generation=1,
                schema_generation=1,
                idempotency_key=uuid.uuid4().hex,
                state=JobState.RUNNING.value,
                lease_owner="w1",
                lease_expires_at=_now() + timedelta(seconds=300),
                attempts=1,
            )
        )
        db.commit()
    return sid, jid, content


# --- embedding erasure race (Fix 1) --------------------------------------------


def test_erasure_committed_midflight_never_restores_embedding(factory):
    from app.memory_claims.embedding import ClaimEmbeddingWorker
    from app.memory_claims.enums import AssertionState, JobState
    from app.memory_claims.models import MemoryClaimAssertion, MemoryClaimEmbeddingJob

    aid, ejid = _seed_assertion_and_embed_job(factory)

    class _ErasingEmbedder:
        def embed(self, text_):
            with factory() as db:  # erasure commits mid-flight
                db.execute(
                    update(MemoryClaimAssertion)
                    .where(MemoryClaimAssertion.assertion_id == aid)
                    .values(effective_state=AssertionState.ERASED.value, embedding=None)
                )
                db.execute(
                    update(MemoryClaimEmbeddingJob)
                    .where(MemoryClaimEmbeddingJob.embed_job_id == ejid)
                    .values(state=JobState.ERASED.value)
                )
                db.commit()
            return ([0.1, 0.2, 0.3], "space-v1")

    ClaimEmbeddingWorker(factory, embedder=_ErasingEmbedder(), worker_id="w1").process_one()
    with factory() as db:
        assert db.get(MemoryClaimAssertion, aid).embedding is None
        assert db.get(MemoryClaimAssertion, aid).effective_state == AssertionState.ERASED.value
        assert db.get(MemoryClaimEmbeddingJob, ejid).state == JobState.ERASED.value


def test_retry_never_resurrects_an_erased_embed_job(factory):
    from app.memory_claims.embedding import ClaimEmbeddingWorker
    from app.memory_claims.enums import JobState
    from app.memory_claims.models import MemoryClaimEmbeddingJob

    aid, ejid = _seed_assertion_and_embed_job(factory)

    class _ErasingFailingEmbedder:
        def embed(self, text_):
            with factory() as db:
                db.execute(
                    update(MemoryClaimEmbeddingJob)
                    .where(MemoryClaimEmbeddingJob.embed_job_id == ejid)
                    .values(state=JobState.ERASED.value)
                )
                db.commit()
            raise RuntimeError("provider down")

    ClaimEmbeddingWorker(factory, embedder=_ErasingFailingEmbedder(), worker_id="w1").process_one()
    with factory() as db:
        assert db.get(MemoryClaimEmbeddingJob, ejid).state == JobState.ERASED.value


# --- source finalization race (Fix 2) ------------------------------------------


def _worker(factory, extractor):
    from app.memory_claims.extraction.worker import ExtractionWorker

    return ExtractionWorker(
        factory, extractor=extractor, source_loader=_ProbeLoader(), worker_id="w1"
    )


def _fake_result():
    from app.memory_claims.extraction.router import ExtractionResult

    return ExtractionResult(
        raw_output=json.dumps(
            [
                {
                    "subject": "user",
                    "predicate": "works_in",
                    "object_type": "entity",
                    "object_value": "Berlin office",
                    "polarity": "positive",
                    "source_span": {"quote": "the user works in the Berlin office"},
                }
            ]
        ),
        provider_id="engine.test",
        model_id="engine.test",
        model_digest="d",
    )


def _count_assertions(factory):
    from app.memory_claims.models import MemoryClaimAssertion

    with factory() as db:
        return db.scalar(select(func.count()).select_from(MemoryClaimAssertion))


def test_source_erased_during_extraction_aborts_finalization(factory):
    from app.memory_claims.enums import JobState

    sid, jid, _ = _seed_source_and_job(factory)

    class _ErasingExtractor:
        def extract(self, source_text):
            with factory() as db:
                db.execute(
                    text("UPDATE claim_src_probe SET erased = true WHERE id = :i"), {"i": sid}
                )
                db.commit()
            return _fake_result()

    outcome = _worker(factory, _ErasingExtractor()).process_job(jid)
    assert outcome.state == JobState.TERMINAL_FAILED.value
    assert _count_assertions(factory) == 0


def test_source_modified_during_extraction_aborts_finalization(factory):
    from app.memory_claims.enums import JobState

    sid, jid, _ = _seed_source_and_job(factory)

    class _MutatingExtractor:
        def extract(self, source_text):
            with factory() as db:
                db.execute(
                    text("UPDATE claim_src_probe SET content_hash = 'changed' WHERE id = :i"),
                    {"i": sid},
                )
                db.commit()
            return _fake_result()

    outcome = _worker(factory, _MutatingExtractor()).process_job(jid)
    assert outcome.state == JobState.TERMINAL_FAILED.value
    assert _count_assertions(factory) == 0


def test_lease_revocation_aborts_finalization(factory):
    from app.memory_claims.models import MemoryClaimExtractionJob

    sid, jid, _ = _seed_source_and_job(factory)
    with factory() as db:  # another worker reclaims the lease
        db.execute(
            update(MemoryClaimExtractionJob)
            .where(MemoryClaimExtractionJob.job_id == jid)
            .values(lease_owner="w2")
        )
        db.commit()

    class _E:
        def extract(self, s):
            return _fake_result()

    outcome = _worker(factory, _E()).process_job(jid)
    assert outcome.reason == "lease_lost_or_not_running"
    assert _count_assertions(factory) == 0


def test_duplicate_finalization_creates_no_second_claim(factory):
    from app.memory_claims.enums import JobState
    from app.memory_claims.models import MemoryClaimExtractionJob

    sid, jid, _ = _seed_source_and_job(factory)

    class _E:
        def extract(self, s):
            return _fake_result()

    worker = _worker(factory, _E())
    assert worker.process_job(jid).assertions_created == 1
    # Reclaim (crash + lease-expiry) and finalize again: dedup -> no duplicate.
    with factory() as db:
        db.execute(
            update(MemoryClaimExtractionJob)
            .where(MemoryClaimExtractionJob.job_id == jid)
            .values(
                state=JobState.RUNNING.value,
                lease_owner="w1",
                lease_expires_at=_now() + timedelta(seconds=300),
            )
        )
        db.commit()
    worker.process_job(jid)
    assert _count_assertions(factory) == 1


def test_for_share_lock_serializes_source_invalidation(factory):
    """The FOR SHARE lock the loader takes blocks a concurrent source UPDATE."""
    sid, jid, _ = _seed_source_and_job(factory)
    holder = factory()
    try:
        holder.execute(
            text("SELECT content_hash FROM claim_src_probe WHERE id = :i FOR SHARE"), {"i": sid}
        ).first()
        with factory() as other:
            other.execute(text("SET lock_timeout = '500ms'"))
            with pytest.raises(sa.exc.OperationalError):
                other.execute(
                    text("UPDATE claim_src_probe SET erased = true WHERE id = :i"), {"i": sid}
                )
                other.commit()
    finally:
        holder.rollback()
        holder.close()


def test_terminal_does_not_clobber_a_reclaimed_job(factory):
    """P1: after worker A rolls back its finalize lock and its lease expires,
    worker B can reclaim the job. A's _terminal must NOT mark B's job terminal —
    the conditional WHERE state='running' AND lease_owner=A matches zero rows."""
    from app.memory_claims.enums import ErrorClass, JobState
    from app.memory_claims.extraction.worker import ExtractionWorker
    from app.memory_claims.models import MemoryClaimExtractionJob

    sid, jid, _ = _seed_source_and_job(factory)  # RUNNING, lease_owner='w1'
    # Worker B has since reclaimed the job (RUNNING, lease_owner='B').
    with factory() as db:
        job = db.get(MemoryClaimExtractionJob, jid)
        job.lease_owner = "B"
        job.lease_expires_at = _now() + timedelta(seconds=300)
        db.commit()

    worker_a = ExtractionWorker(
        factory, extractor=None, source_loader=_ProbeLoader(), worker_id="A"
    )
    outcome = worker_a._terminal(jid, ErrorClass.STALE_SOURCE, "source_changed_at_finalize")
    assert outcome.state == "lease_lost_or_not_running"
    with factory() as db:
        job = db.get(MemoryClaimExtractionJob, jid)
        assert job.state == JobState.RUNNING.value  # B's job untouched
        assert job.lease_owner == "B"


def test_expired_lease_cannot_finalize_or_terminate(factory):
    """P1: a worker whose lease has expired (but not yet reclaimed) must not
    finalize or terminally fail the job — it has to yield to a fresh lease."""
    from app.memory_claims.enums import ErrorClass, JobState
    from app.memory_claims.extraction.worker import ExtractionWorker
    from app.memory_claims.models import MemoryClaimExtractionJob

    sid, jid, _ = _seed_source_and_job(factory)  # RUNNING, lease_owner='w1'
    # w1 still owns it, but the lease has expired (reclaimable, not yet reclaimed).
    with factory() as db:
        job = db.get(MemoryClaimExtractionJob, jid)
        job.lease_expires_at = _now() - timedelta(seconds=1)
        db.commit()

    worker = ExtractionWorker(factory, extractor=None, source_loader=_ProbeLoader(), worker_id="w1")
    # _terminal must refuse on the expired lease.
    outcome = worker._terminal(jid, ErrorClass.STALE_SOURCE, "source_changed_at_finalize")
    assert outcome.state == "lease_lost_or_not_running"
    with factory() as db:
        job = db.get(MemoryClaimExtractionJob, jid)
        assert job.state == JobState.RUNNING.value  # untouched — still reclaimable
        assert job.lease_owner == "w1"


def test_retry_does_not_clobber_a_reclaimed_job(factory):
    """P1: _retry must not reschedule/terminate a job whose lease this worker no
    longer holds (expired + reclaimed by another worker)."""
    from app.memory_claims.enums import ErrorClass, JobState
    from app.memory_claims.extraction.worker import ExtractionWorker
    from app.memory_claims.models import MemoryClaimExtractionJob

    sid, jid, _ = _seed_source_and_job(factory)  # RUNNING, lease_owner='w1'
    with factory() as db:
        job = db.get(MemoryClaimExtractionJob, jid)
        job.lease_owner = "B"  # another worker reclaimed it
        job.lease_expires_at = _now() + timedelta(seconds=300)
        db.commit()

    worker_a = ExtractionWorker(
        factory, extractor=None, source_loader=_ProbeLoader(), worker_id="A"
    )
    outcome = worker_a._retry(jid, ErrorClass.PROVIDER_UNAVAILABLE, "provider down")
    assert outcome.state == "lease_lost_or_not_running"
    with factory() as db:
        job = db.get(MemoryClaimExtractionJob, jid)
        assert job.state == JobState.RUNNING.value  # B's job untouched
        assert job.lease_owner == "B"


def test_expired_embedding_lease_is_reclaimed(factory):
    """P1: an embedding job left RUNNING with an expired lease (crashed worker)
    must be reclaimable, not stranded without an embedding or retry."""
    from app.memory_claims.embedding import ClaimEmbeddingWorker
    from app.memory_claims.enums import JobState
    from app.memory_claims.models import MemoryClaimEmbeddingJob

    _aid, ejid = _seed_assertion_and_embed_job(factory)
    with factory() as db:
        job = db.get(MemoryClaimEmbeddingJob, ejid)
        job.state = JobState.RUNNING.value
        job.lease_owner = "dead-embed-worker"
        job.lease_expires_at = _now() - timedelta(seconds=1)  # expired
        db.commit()

    claimed = ClaimEmbeddingWorker(factory, worker_id="eb2").claim_one()
    assert claimed == ejid
    with factory() as db:
        job = db.get(MemoryClaimEmbeddingJob, ejid)
        assert job.state == JobState.RUNNING.value
        assert job.lease_owner == "eb2"  # reclaimed by the live worker


def test_reclaimed_embedding_job_rejects_stale_completion(factory):
    """P1 (Greptile): after worker A's lease expires and worker B reclaims the
    still-RUNNING embedding job, A's late completion must be a no-op — it must NOT
    clear B's lease, install a stale result, or finalize the replacement's job."""
    from app.memory_claims.embedding import ClaimEmbeddingWorker
    from app.memory_claims.enums import ErrorClass, JobState
    from app.memory_claims.models import MemoryClaimEmbeddingJob

    _aid, ejid = _seed_assertion_and_embed_job(factory)
    worker_a = ClaimEmbeddingWorker(factory, worker_id="A")
    assert worker_a.claim_one() == ejid  # A holds the lease
    with factory() as db:  # A's provider call overruns; its lease expires
        job = db.get(MemoryClaimEmbeddingJob, ejid)
        job.lease_expires_at = _now() - timedelta(seconds=1)
        db.commit()
    assert ClaimEmbeddingWorker(factory, worker_id="B").claim_one() == ejid  # B reclaims

    # A returns late and tries to finalize the job it no longer owns.
    with factory() as db:
        rc = worker_a._complete_running_job(
            db,
            job_id=ejid,
            values={
                "state": JobState.COMPLETED.value,
                "error_class": ErrorClass.NONE.value,
                "last_error": "stale-A",
            },
        )
        db.commit()
    assert rc == 0  # A's stale write matched nothing

    with factory() as db:
        job = db.get(MemoryClaimEmbeddingJob, ejid)
        assert job.state == JobState.RUNNING.value  # not finalized by A
        assert job.lease_owner == "B"  # B still holds the lease
        assert job.last_error != "stale-A"


def test_stale_worker_does_not_overwrite_a_reclaimed_embedding(factory):
    """P1 (Greptile): worker A's lease expires mid-embed; worker B reclaims and
    finalizes with its own vector. A's late finalize must write NOTHING — not even
    the ACTIVE assertion's vector — so B's embedding is never overwritten by A's
    stale result (which could then propagate to Qdrant)."""
    from app.memory_claims.embedding import ClaimEmbeddingWorker
    from app.memory_claims.enums import JobState
    from app.memory_claims.models import MemoryClaimAssertion, MemoryClaimEmbeddingJob

    aid, ejid = _seed_assertion_and_embed_job(factory)

    class _Fixed:
        def __init__(self, vec):
            self._vec = vec

        def embed(self, _text):
            return list(self._vec), "space-x"

    class _ReclaimingEmbedder:
        """A's embedder: mid-embed, expire A's lease and let B reclaim + finalize."""

        def embed(self, _text):
            with factory() as db:
                job = db.get(MemoryClaimEmbeddingJob, ejid)
                job.lease_expires_at = _now() - timedelta(seconds=1)  # A overran
                db.commit()
            ClaimEmbeddingWorker(
                factory, embedder=_Fixed([9.0, 9.0, 9.0, 9.0]), worker_id="B"
            ).process_one()
            return [1.0, 1.0, 1.0, 1.0], "space-x"  # A's stale vector

    ClaimEmbeddingWorker(factory, embedder=_ReclaimingEmbedder(), worker_id="A").process_one()

    with factory() as db:
        assertion = db.get(MemoryClaimAssertion, aid)
        assert assertion.embedding == [9.0, 9.0, 9.0, 9.0]  # B's, not A's stale [1,1,1,1]
        job = db.get(MemoryClaimEmbeddingJob, ejid)
        assert job.state == JobState.COMPLETED.value  # completed once, by B
        assert job.lease_owner is None


def test_leased_projection_row_is_not_double_claimed(factory):
    """A projection intent under an active (unexpired) lease is not re-claimed by
    another worker; delivery is idempotent, but redundant delivery is avoided."""
    from app.memory_claims.enums import OutboxState, ProjectionOp
    from app.memory_claims.models import MemoryClaimProjectionOutbox
    from app.memory_claims.projection import ClaimProjectionWorker

    aid, _ = _seed_assertion_and_embed_job(factory)
    with factory() as db:
        db.add(
            MemoryClaimProjectionOutbox(
                tenant_id="t1",
                memory_domain="simorgh",
                assertion_id=aid,
                target="qdrant",
                operation=ProjectionOp.UPSERT.value,
                point_identity=aid,
                state=OutboxState.PENDING.value,
            )
        )
        db.commit()

    first = ClaimProjectionWorker(factory, sink=object(), worker_id="p1").claim_batch()
    assert len(first) == 1  # p1 leased it
    # p2 must NOT re-claim the leased row before the lease expires.
    second = ClaimProjectionWorker(factory, sink=object(), worker_id="p2").claim_batch()
    assert second == []
    # Once the lease expires, it becomes reclaimable (crash recovery).
    with factory() as db:
        row = db.get(MemoryClaimProjectionOutbox, first[0])
        row.lease_expires_at = _now() - timedelta(seconds=1)
        db.commit()
    third = ClaimProjectionWorker(factory, sink=object(), worker_id="p3").claim_batch()
    assert third == [first[0]]
