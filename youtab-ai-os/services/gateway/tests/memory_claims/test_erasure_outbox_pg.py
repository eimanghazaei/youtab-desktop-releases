"""Real-PostgreSQL proofs for the durable erasure outbox (ADR-0068 §5.9).

The Owner mandated a durable erasure event/outbox: the source-forget transaction
records one scoped, idempotent erasure *request*, and a least-privilege
maintenance worker propagates it across the claim substrate. These interleave real
transactions on real PostgreSQL to prove:

* the enqueue is atomic and idempotent (a second forget of the same source is a
  no-op);
* the worker propagates erasure to jobs, assertions (redacted + ERASED, embedding
  cleared), embedding jobs and projection-delete intents, and marks the event
  DELIVERED only when a re-scan proves nothing non-erased remains;
* a semantic fact whose last valid provenance disappears is removed, while a fact
  still supported by another source survives;
* erasure wins against a concurrent embedding write;
* replay/restore never resurrects an erased assertion or a deleted fact;
* a crashed worker's leased event is reclaimed;
* a concurrent activation that slips in after the erase snapshot keeps the event
  PENDING (never a false completion).

Fails closed: skips (or, with YOUTAB_REQUIRE_MEMORY_CLAIMS_PG=1, fails) when no
disposable PostgreSQL is configured.
"""

from __future__ import annotations

import importlib.util
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import func, select, text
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
_SPEC = importlib.util.spec_from_file_location("_migration_0117_erasure", _MIGRATION_PATH)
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
    sm = sessionmaker(bind=engine, class_=Session, expire_on_commit=False)
    try:
        yield sm
    finally:
        with engine.begin() as conn:
            for t in _CLAIM_TABLES_REVERSED:
                conn.exec_driver_sql(f"DROP TABLE IF EXISTS {t} CASCADE")
        engine.dispose()


from app.memory_claims.enums import AssertionState, JobState, OutboxState, ProjectionOp
from app.memory_claims.erasure_worker import ClaimErasureWorker
from app.memory_claims.models import (
    MemoryClaimAssertion,
    MemoryClaimEmbeddingJob,
    MemoryClaimErasureEvent,
    MemoryClaimExtractionJob,
    MemoryClaimProjectionOutbox,
    MemorySemanticFact,
)
from app.memory_claims.scope import ClaimScope
from app.memory_claims.write_hook import enqueue_source_erasure

_SCOPE = ClaimScope(tenant_id="t1", user_id="u1")


def _seed_source(
    sm,
    *,
    source_id: str,
    fact_id: str,
    fact_fingerprint: str,
    n: int = 1,
    embedded: bool = True,
) -> list[str]:
    """One COMPLETED job, one shared fact, ``n`` ACTIVE assertions + intents."""

    jid = uuid.uuid4().hex
    aids: list[str] = []
    with sm() as db:
        db.add(
            MemoryClaimExtractionJob(
                job_id=jid,
                tenant_id="t1",
                user_id="u1",
                memory_domain="simorgh",
                source_memory_id=source_id,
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
        if not db.get(MemorySemanticFact, fact_id):
            db.add(
                MemorySemanticFact(
                    fact_id=fact_id,
                    tenant_id="t1",
                    user_id="u1",
                    memory_domain="simorgh",
                    fingerprint=fact_fingerprint,
                    subject="user",
                    predicate="uses",
                    object_type="entity",
                    object_value="Slack",
                    polarity="positive",
                    qualifiers={},
                )
            )
            db.flush()
        for _ in range(n):
            aid = uuid.uuid4().hex
            aids.append(aid)
            db.add(
                MemoryClaimAssertion(
                    assertion_id=aid,
                    tenant_id="t1",
                    user_id="u1",
                    memory_domain="simorgh",
                    job_id=jid,
                    semantic_fact_id=fact_id,
                    source_memory_id=source_id,
                    source_generation=1,
                    source_content_hash="h",
                    fingerprint=uuid.uuid4().hex[:16],
                    slot_fingerprint="slot1",
                    subject="user",
                    predicate="uses",
                    object_type="entity",
                    object_value="Slack",
                    polarity="positive",
                    qualifiers={"team": "eng"},
                    unit=None,
                    trust_source="ai_inferred",
                    effective_state=AssertionState.ACTIVE.value,
                    embedding=[0.1, 0.2] if embedded else None,
                    embedding_space_id="space-v1" if embedded else None,
                )
            )
            db.flush()
            db.add(
                MemoryClaimEmbeddingJob(
                    embed_job_id=uuid.uuid4().hex,
                    tenant_id="t1",
                    user_id="u1",
                    memory_domain="simorgh",
                    assertion_id=aid,
                    source_content_hash="h",
                    source_generation=1,
                    state=JobState.COMPLETED.value,
                )
            )
            db.add(
                MemoryClaimProjectionOutbox(
                    tenant_id="t1",
                    user_id="u1",
                    memory_domain="simorgh",
                    assertion_id=aid,
                    target="qdrant",
                    operation=ProjectionOp.UPSERT.value,
                    point_identity=aid,
                    state=OutboxState.DELIVERED.value,
                )
            )
        db.commit()
    return aids


def _enqueue(sm, source_id: str, monkeypatch) -> str | None:
    monkeypatch.setenv("MEMORY_CLAIMS_ERASURE_ENABLED", "1")
    with sm() as db:
        eid = enqueue_source_erasure(db, scope=_SCOPE, source_memory_id=source_id, reason="forget")
        db.commit()
    return eid


# --- enqueue: atomic + idempotent ---------------------------------------------


def test_enqueue_off_by_default_writes_nothing(factory, monkeypatch):
    monkeypatch.delenv("MEMORY_CLAIMS_ERASURE_ENABLED", raising=False)
    with factory() as db:
        assert enqueue_source_erasure(db, scope=_SCOPE, source_memory_id="s1", reason="x") is None
        db.commit()
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(MemoryClaimErasureEvent)) == 0


def test_enqueue_is_idempotent(factory, monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_ERASURE_ENABLED", "1")
    with factory() as db:
        first = enqueue_source_erasure(db, scope=_SCOPE, source_memory_id="s1", reason="a")
        # A second forget of the same source in the same tx is a no-op; the memory
        # write (here, the outer tx) still commits.
        second = enqueue_source_erasure(db, scope=_SCOPE, source_memory_id="s1", reason="b")
        db.commit()
    assert first is not None and second is None
    with factory() as db:
        rows = db.scalars(select(MemoryClaimErasureEvent)).all()
        assert len(rows) == 1
        assert rows[0].state == OutboxState.PENDING.value
        assert rows[0].source_memory_id == "s1"


# --- worker propagation --------------------------------------------------------


def test_worker_propagates_and_removes_orphaned_fact(factory, monkeypatch):
    aids = _seed_source(factory, source_id="s1", fact_id="f1", fact_fingerprint="fp-f1", n=2)
    eid = _enqueue(factory, "s1", monkeypatch)
    assert eid is not None

    done = ClaimErasureWorker(factory, worker_id="ew1").process_one()
    assert done == eid

    with factory() as db:
        event = db.get(MemoryClaimErasureEvent, eid)
        assert event.state == OutboxState.DELIVERED.value
        assert event.propagated_at is not None
        assert event.report["assertions_erased"] == 2
        assert event.report["semantic_facts_removed"] == 1

        # Jobs and embedding jobs cancelled.
        assert set(db.scalars(select(MemoryClaimExtractionJob.state)).all()) == {
            JobState.ERASED.value
        }
        assert set(db.scalars(select(MemoryClaimEmbeddingJob.state)).all()) == {
            JobState.ERASED.value
        }
        # Assertions ERASED, embedding cleared, content redacted, fact detached.
        rows = db.scalars(select(MemoryClaimAssertion)).all()
        assert {r.assertion_id for r in rows} == set(aids)
        for r in rows:
            assert r.effective_state == AssertionState.ERASED.value
            assert r.embedding is None and r.embedding_space_id is None
            assert r.subject == "[erased]" and r.predicate == "[erased]"
            assert r.object_value is None and r.qualifiers == {}
            assert r.semantic_fact_id is None
        # Convergent projection DELETE intents queued (one per assertion).
        deletes = db.scalars(
            select(MemoryClaimProjectionOutbox).where(
                MemoryClaimProjectionOutbox.operation == ProjectionOp.DELETE.value
            )
        ).all()
        assert len(deletes) == 2
        # Orphaned fact tombstoned in place (last provenance gone): the row
        # remains for audit but its de-identified content is redacted.
        fact = db.get(MemorySemanticFact, "f1")
        assert fact is not None
        assert fact.subject == "[erased]" and fact.predicate == "[erased]"
        assert fact.object_value is None
        assert fact.fingerprint == "erased:f1"


def test_fact_with_other_source_provenance_is_retained(factory, monkeypatch):
    # Two sources share fact f1; erasing s1 must not remove a fact s2 still supports.
    _seed_source(factory, source_id="s1", fact_id="f1", fact_fingerprint="fp-f1", n=1)
    _seed_source(factory, source_id="s2", fact_id="f1", fact_fingerprint="fp-f1", n=1)
    eid = _enqueue(factory, "s1", monkeypatch)

    ClaimErasureWorker(factory, worker_id="ew1").process_one()

    with factory() as db:
        event = db.get(MemoryClaimErasureEvent, eid)
        assert event.state == OutboxState.DELIVERED.value
        assert event.report["semantic_facts_retained"] == 1
        assert event.report["semantic_facts_removed"] == 0
        # Fact still present; s2's assertion still supports it, s1's is erased.
        assert db.get(MemorySemanticFact, "f1") is not None
        s2_active = db.scalars(
            select(MemoryClaimAssertion).where(
                MemoryClaimAssertion.source_memory_id == "s2",
                MemoryClaimAssertion.effective_state == AssertionState.ACTIVE.value,
            )
        ).all()
        assert len(s2_active) == 1 and s2_active[0].semantic_fact_id == "f1"


def test_erasure_wins_over_a_committed_embedding(factory, monkeypatch):
    # An active assertion carries a freshly written vector; erasure must clear it.
    aids = _seed_source(
        factory, source_id="s1", fact_id="f1", fact_fingerprint="fp-f1", n=1, embedded=True
    )
    with factory() as db:  # a late embedding write commits before erasure runs
        db.execute(
            text(
                "UPDATE memory_claim_assertions SET embedding = '[9,9,9]', "
                "embedding_space_id = 'late' WHERE assertion_id = :a"
            ),
            {"a": aids[0]},
        )
        db.commit()

    _enqueue(factory, "s1", monkeypatch)
    ClaimErasureWorker(factory, worker_id="ew1").process_one()

    with factory() as db:
        row = db.get(MemoryClaimAssertion, aids[0])
        assert row.effective_state == AssertionState.ERASED.value
        assert row.embedding is None and row.embedding_space_id is None


def test_replay_does_not_resurrect(factory, monkeypatch):
    _seed_source(factory, source_id="s1", fact_id="f1", fact_fingerprint="fp-f1", n=1)
    eid = _enqueue(factory, "s1", monkeypatch)
    worker = ClaimErasureWorker(factory, worker_id="ew1")
    worker.process_one()

    # Replay: a second forget request is idempotent, and re-processing changes
    # nothing — the assertion stays ERASED, the fact stays gone.
    with factory() as db:
        again = enqueue_source_erasure(db, scope=_SCOPE, source_memory_id="s1", reason="again")
        db.commit()
    assert again is None
    assert worker.process_one() is None  # nothing claimable

    with factory() as db:
        assert db.get(MemoryClaimErasureEvent, eid).state == OutboxState.DELIVERED.value
        states = set(db.scalars(select(MemoryClaimAssertion.effective_state)).all())
        assert states == {AssertionState.ERASED.value}
        # Replay does not resurrect: the fact stays tombstoned (content redacted).
        fact = db.get(MemorySemanticFact, "f1")
        assert fact is not None and fact.subject == "[erased]"


def test_crashed_worker_lease_is_reclaimed(factory, monkeypatch):
    _seed_source(factory, source_id="s1", fact_id="f1", fact_fingerprint="fp-f1", n=1)
    eid = _enqueue(factory, "s1", monkeypatch)
    # Simulate a crashed worker: the event is leased but its lease has expired and
    # it is still PENDING.
    with factory() as db:
        event = db.get(MemoryClaimErasureEvent, eid)
        event.lease_owner = "dead-worker"
        event.lease_expires_at = _now() - timedelta(seconds=1)
        event.attempts = 1
        db.commit()

    done = ClaimErasureWorker(factory, worker_id="ew2").process_one()
    assert done == eid
    with factory() as db:
        assert db.get(MemoryClaimErasureEvent, eid).state == OutboxState.DELIVERED.value


def test_failing_erasure_stays_pending_never_dead(factory, monkeypatch):
    # A repeatedly-failing erasure must NEVER be dead-lettered into a state the
    # worker skips — that would leave live claims un-erased with no recovery. It
    # stays PENDING and reclaimable, retried until it converges.
    _seed_source(factory, source_id="s1", fact_id="f1", fact_fingerprint="fp-f1", n=1)
    _enqueue(factory, "s1", monkeypatch)
    monkeypatch.setenv("MEMORY_CLAIMS_MAX_ATTEMPTS", "1")  # tiny bound

    import app.memory_claims.erasure_worker as ew_mod

    def _always_fail(session, **kwargs):
        raise RuntimeError("propagation backend down")

    monkeypatch.setattr(ew_mod, "erase_source", _always_fail)
    worker = ClaimErasureWorker(factory, worker_id="ew1")
    for _ in range(4):
        with factory() as db:
            row = db.scalars(select(MemoryClaimErasureEvent)).first()
            row.next_retry_at = None  # clear backoff so the next claim retries now
            row.lease_expires_at = None
            db.commit()
        worker.process_one()

    with factory() as db:
        event = db.scalars(select(MemoryClaimErasureEvent)).first()
        assert event.state == OutboxState.PENDING.value  # never DEAD
        assert int(event.attempts) >= 3  # kept retrying past the bound
        assert event.next_retry_at is not None


def test_concurrent_activation_keeps_event_pending(factory, monkeypatch):
    # A new ACTIVE assertion for the source slips in *after* erase_source's
    # snapshot; the worker's re-scan must find it and NOT mark the event DELIVERED.
    aids = _seed_source(factory, source_id="s1", fact_id="f1", fact_fingerprint="fp-f1", n=1)
    eid = _enqueue(factory, "s1", monkeypatch)

    import app.memory_claims.erasure_worker as ew_mod

    real_erase = ew_mod.erase_source

    def _erase_then_inject(session, **kwargs):
        report = real_erase(session, **kwargs)
        # A racing finalization activated a fresh assertion under the same source
        # after our snapshot; reuse the seeded job (RESTRICT FK) but a new id.
        job_id = session.scalar(
            select(MemoryClaimExtractionJob.job_id).where(
                MemoryClaimExtractionJob.source_memory_id == kwargs["source_memory_id"]
            )
        )
        session.add(
            MemoryClaimAssertion(
                assertion_id=uuid.uuid4().hex,
                tenant_id="t1",
                user_id="u1",
                memory_domain="simorgh",
                job_id=job_id,
                source_memory_id=kwargs["source_memory_id"],
                source_generation=1,
                source_content_hash="h",
                fingerprint=uuid.uuid4().hex[:16],
                slot_fingerprint="slot2",
                subject="user",
                predicate="likes",
                object_type="entity",
                object_value="Zoom",
                polarity="positive",
                qualifiers={},
                trust_source="ai_inferred",
                effective_state=AssertionState.ACTIVE.value,
            )
        )
        session.flush()
        return report

    monkeypatch.setattr(ew_mod, "erase_source", _erase_then_inject)
    ClaimErasureWorker(factory, worker_id="ew1").process_one()

    with factory() as db:
        event = db.get(MemoryClaimErasureEvent, eid)
        # Never a false completion: the leftover keeps it PENDING for a later pass.
        assert event.state == OutboxState.PENDING.value
        assert event.next_retry_at is not None
        assert event.report["remaining_unerased"] >= 1
        # The originally-seeded assertion was still erased in that same pass.
        assert db.get(MemoryClaimAssertion, aids[0]).effective_state == AssertionState.ERASED.value


def test_fact_with_only_superseded_provenance_is_tombstoned(factory, monkeypatch):
    # Fact f1 is linked to an ACTIVE assertion (source s1) and a SUPERSEDED one
    # (source s2). Erasing s1 leaves only the superseded link — which is NOT valid
    # current provenance — so f1 must still be tombstoned, not retained.
    from app.memory_claims.enums import AssertionState, JobState

    _seed_source(factory, source_id="s1", fact_id="f1", fact_fingerprint="fp-f1", n=1)
    # A second, SUPERSEDED assertion for s2 also points at f1.
    jid = uuid.uuid4().hex
    with factory() as db:
        db.add(
            MemoryClaimExtractionJob(
                job_id=jid,
                tenant_id="t1",
                user_id="u1",
                memory_domain="simorgh",
                source_memory_id="s2",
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
                assertion_id=uuid.uuid4().hex,
                tenant_id="t1",
                user_id="u1",
                memory_domain="simorgh",
                job_id=jid,
                semantic_fact_id="f1",
                source_memory_id="s2",
                source_generation=1,
                source_content_hash="h",
                fingerprint=uuid.uuid4().hex[:16],
                slot_fingerprint="slot2",
                subject="user",
                predicate="uses",
                object_type="entity",
                object_value="Slack",
                polarity="positive",
                qualifiers={},
                trust_source="ai_inferred",
                effective_state=AssertionState.SUPERSEDED.value,
            )
        )
        db.commit()

    _enqueue(factory, "s1", monkeypatch)
    ClaimErasureWorker(factory, worker_id="ew1").process_one()

    with factory() as db:
        fact = db.get(MemorySemanticFact, "f1")
        assert fact is not None
        # Tombstoned: the only remaining link is superseded (no valid provenance).
        assert fact.subject == "[erased]" and fact.fingerprint == "erased:f1"


def test_reclaimed_erasure_is_not_double_run(factory, monkeypatch):
    # Worker A claims an erasure event; its lease then expires and worker B
    # reclaims it. A's process_one must NOT run erase_source again (which would
    # append duplicate authority/lifecycle/projection rows) — it sees the event is
    # no longer leased to it and yields.
    _seed_source(factory, source_id="s1", fact_id="f1", fact_fingerprint="fp-f1", n=1)
    eid = _enqueue(factory, "s1", monkeypatch)

    worker_a = ClaimErasureWorker(factory, worker_id="A")
    claimed = worker_a.claim_one()  # A leases it (lease_owner=A)
    assert claimed == eid
    # B reclaims the still-PENDING event (A's lease expired).
    with factory() as db:
        event = db.get(MemoryClaimErasureEvent, eid)
        event.lease_owner = "B"
        db.commit()

    import app.memory_claims.erasure_worker as ew_mod

    calls = {"n": 0}
    real = ew_mod.erase_source

    def _counting(session, **kwargs):
        calls["n"] += 1
        return real(session, **kwargs)

    monkeypatch.setattr(ew_mod, "erase_source", _counting)
    worker_a.process_one()  # A must yield (not its lease anymore)
    assert calls["n"] == 0  # erase_source not run by A
    with factory() as db:
        assert db.get(MemoryClaimErasureEvent, eid).state == OutboxState.PENDING.value


def test_expired_erasure_lease_is_not_held(factory, monkeypatch):
    # Greptile P1 (2026-09-08): a worker that resumes AFTER its lease expires but
    # BEFORE another worker changes the owner must NOT run erase_source — the event
    # is already eligible for reclamation, so proceeding could commit authority /
    # lifecycle / projection-delete effects concurrently with a reclaiming worker,
    # duplicating or reordering immutable records. process_one gates erase_source on
    # `_lease_held` (PENDING + owned-by-me + UNEXPIRED); this proves that guard
    # rejects an expired lease even when the owner is still us. (The end-to-end
    # owner-changed reclaim is covered by test_reclaimed_erasure_is_not_double_run.)
    _seed_source(factory, source_id="se", fact_id="fe", fact_fingerprint="fp-fe", n=1)
    eid = _enqueue(factory, "se", monkeypatch)

    worker_a = ClaimErasureWorker(factory, worker_id="A")
    assert worker_a.claim_one() == eid  # A leases it (lease_owner=A, valid lease)
    now = datetime.now(timezone.utc)
    with factory() as db:
        event = db.get(MemoryClaimErasureEvent, eid)
        assert event.lease_owner == "A"
        # Fresh, unexpired lease held by us -> HELD.
        event.lease_expires_at = now + timedelta(seconds=30)
        assert worker_a._lease_held(event, now) is True
        # Lease expired, owner still us -> NOT held (must yield, stays reclaimable).
        event.lease_expires_at = now - timedelta(seconds=1)
        assert worker_a._lease_held(event, now) is False
        # Reclaimed by another worker -> NOT held.
        event.lease_expires_at = now + timedelta(seconds=30)
        event.lease_owner = "B"
        assert worker_a._lease_held(event, now) is False


def test_fail_does_not_clear_a_reclaiming_workers_lease(factory, monkeypatch):
    # Greptile P1 (2026-09-08): after worker A's erase_source fails and rolls back,
    # A's _fail must NOT clear the lease of a worker B that reclaimed the event in
    # the meantime — doing so strands B (its ownership check fails) and delays the
    # privacy-critical erasure until the deferred retry (up to 600s). _fail now
    # requires _lease_held before touching the lease.
    _seed_source(factory, source_id="sf", fact_id="ff", fact_fingerprint="fp-ff", n=1)
    eid = _enqueue(factory, "sf", monkeypatch)

    worker_a = ClaimErasureWorker(factory, worker_id="A")
    assert worker_a.claim_one() == eid  # A leases it
    # B reclaims it with a fresh valid lease (A's slow erase_source then fails).
    b_expiry = datetime.now(timezone.utc) + timedelta(seconds=30)
    with factory() as db:
        event = db.get(MemoryClaimErasureEvent, eid)
        event.lease_owner = "B"
        event.lease_expires_at = b_expiry
        db.commit()

    from app.memory_claims.config import limits as _limits

    worker_a._fail(eid, _limits(), reason="A's propagation failed")

    with factory() as db:
        event = db.get(MemoryClaimErasureEvent, eid)
        # B's lease is intact — A did not clobber it.
        assert event.lease_owner == "B"
        assert event.lease_expires_at is not None
        assert event.state == OutboxState.PENDING.value


def test_erasure_event_carries_workspace_scope(factory, monkeypatch):
    # Regression (Greptile P1): a WORKSPACE-scoped forget must produce a
    # workspace-scoped erasure event (and, since descendants copy the event's scope,
    # workspace-scoped authority/lifecycle/projection rows). A dropped workspace would
    # stamp workspace_id=NULL, which the RLS predicate treats as workspace-neutral —
    # exposing the rows to the same tenant/user in OTHER workspaces. The store forget
    # path now carries row.workspace_id into the ClaimScope; this proves the scope
    # flows into the durable event.
    monkeypatch.setenv("MEMORY_CLAIMS_ERASURE_ENABLED", "1")
    scope = ClaimScope(tenant_id="t1", user_id="u1", workspace_id="w1")
    with factory() as db:
        eid = enqueue_source_erasure(db, scope=scope, source_memory_id="sw", reason="forget")
        db.commit()
    assert eid is not None
    with factory() as db:
        event = db.get(MemoryClaimErasureEvent, eid)
        assert event.workspace_id == "w1", "erasure event dropped the workspace scope"
        assert event.tenant_id == "t1" and event.user_id == "u1"
