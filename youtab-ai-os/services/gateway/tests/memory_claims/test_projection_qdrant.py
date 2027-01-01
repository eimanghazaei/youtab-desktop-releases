"""Real-Qdrant proofs for the claim projection sink (ADR-0068 §5.7/2.8).

The projection to Qdrant is a rebuildable, non-authoritative sink, default OFF.
These run the real :class:`ClaimProjectionWorker` and :class:`QdrantClaimSink`
against a disposable Qdrant on isolated infra (never production) to prove:

* the point identity is deterministic and tenant-scoped;
* upsert is idempotent (delivering the same intent twice leaves one point);
* a superseded/retracted assertion converges to a point delete;
* an erasure intent deletes the point;
* a permanently failing sink dead-letters the intent (state DEAD) rather than
  retrying forever;
* the projection can be rebuilt from PostgreSQL after a total Qdrant loss, and the
  canonical claim survives that loss — Qdrant is never the authority.

Needs BOTH a PostgreSQL DSN (claim substrate) and a Qdrant URL. Fails closed:
skips (or, with YOUTAB_REQUIRE_MEMORY_CLAIMS_QDRANT=1, fails) when either is
absent.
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
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

_REQUIRED = os.environ.get("YOUTAB_REQUIRE_MEMORY_CLAIMS_QDRANT") == "1"
_PG_URL = os.environ.get("MEMORY_CLAIMS_TEST_DATABASE_URL") or os.environ.get(
    "TEST_DATABASE_URL", ""
)
_QDRANT_URL = os.environ.get("MEMORY_CLAIMS_QDRANT_TEST_URL", "")
if not (_PG_URL.startswith("postgresql") and _QDRANT_URL):
    if _REQUIRED:  # pragma: no cover
        raise RuntimeError("YOUTAB_REQUIRE_MEMORY_CLAIMS_QDRANT=1 but PG/Qdrant not configured")
    pytestmark = pytest.mark.skip(reason="no disposable PostgreSQL+Qdrant configured")

_MIGRATION_PATH = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0117_memory_claims.py"
)
_SPEC = importlib.util.spec_from_file_location("_migration_0117_qdrant", _MIGRATION_PATH)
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

_VECTOR = [0.1, 0.2, 0.3, 0.4]

from app.memory_claims.enums import AssertionState, JobState, OutboxState, ProjectionOp
from app.memory_claims.models import (
    MemoryClaimAssertion,
    MemoryClaimExtractionJob,
    MemoryClaimProjectionOutbox,
)
from app.memory_claims.projection import (
    ClaimProjectionWorker,
    QdrantClaimSink,
    qdrant_point_id,
    rebuild_projection_from_postgres,
)
from app.memory_claims.scope import ClaimScope

_SCOPE = ClaimScope(tenant_id="t1", user_id="u1")


@pytest.fixture()
def env(monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_PROJECTION_ENABLED", "1")
    from qdrant_client import QdrantClient

    engine = sa.create_engine(_PG_URL)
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

    client = QdrantClient(url=_QDRANT_URL, timeout=15)
    collection = f"memory_claims_test_{uuid.uuid4().hex[:8]}"
    sink = QdrantClaimSink(client, collection=collection, vector_size=len(_VECTOR))
    sink.ensure_collection()
    try:
        yield sm, sink, client, collection
    finally:
        try:
            client.delete_collection(collection_name=collection)
        except Exception:  # noqa: BLE001 - best-effort cleanup
            pass
        with engine.begin() as conn:
            for t in _CLAIM_TABLES_REVERSED:
                conn.exec_driver_sql(f"DROP TABLE IF EXISTS {t} CASCADE")
        engine.dispose()


def _count(client, collection) -> int:
    return int(client.count(collection_name=collection, exact=True).count)


def _seed_active(sm, *, source_id="s1", n=1, embedded=True) -> list[str]:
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
                    qualifiers={},
                    trust_source="ai_inferred",
                    effective_state=AssertionState.ACTIVE.value,
                    embedding=list(_VECTOR) if embedded else None,
                    embedding_space_id="space-v1" if embedded else None,
                )
            )
            db.flush()
            db.add(
                MemoryClaimProjectionOutbox(
                    tenant_id="t1",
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
    return aids


def test_point_identity_is_deterministic_and_tenant_scoped():
    a = qdrant_point_id(tenant_id="t1", point_identity="x")
    assert a == qdrant_point_id(tenant_id="t1", point_identity="x")  # deterministic
    assert a != qdrant_point_id(tenant_id="t2", point_identity="x")  # tenant-scoped
    uuid.UUID(a)  # a valid Qdrant point id


def test_upsert_is_idempotent(env):
    sm, sink, client, collection = env
    _seed_active(sm, n=1)
    worker = ClaimProjectionWorker(sm, sink=sink)
    assert worker.deliver_once() == 1
    assert _count(client, collection) == 1
    # Re-enqueue the SAME assertion; delivering again converges on the same point.
    with sm() as db:
        aid = db.scalars(select(MemoryClaimAssertion.assertion_id)).first()
        db.add(
            MemoryClaimProjectionOutbox(
                tenant_id="t1",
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
    assert worker.deliver_once() == 1
    assert _count(client, collection) == 1  # still one point, not two


def test_superseded_assertion_converges_to_delete(env):
    sm, sink, client, collection = env
    aids = _seed_active(sm, n=1)
    worker = ClaimProjectionWorker(sm, sink=sink)
    worker.deliver_once()
    assert _count(client, collection) == 1
    # The assertion is superseded; a fresh projection intent must delete the point.
    with sm() as db:
        a = db.get(MemoryClaimAssertion, aids[0])
        a.effective_state = AssertionState.SUPERSEDED.value
        db.add(
            MemoryClaimProjectionOutbox(
                tenant_id="t1",
                user_id="u1",
                memory_domain="simorgh",
                assertion_id=aids[0],
                target="qdrant",
                operation=ProjectionOp.UPSERT.value,
                point_identity=aids[0],
                state=OutboxState.PENDING.value,
            )
        )
        db.commit()
    worker.deliver_once()
    assert _count(client, collection) == 0


def test_erasure_intent_deletes_the_point(env):
    sm, sink, client, collection = env
    aids = _seed_active(sm, n=1)
    worker = ClaimProjectionWorker(sm, sink=sink)
    worker.deliver_once()
    assert _count(client, collection) == 1
    with sm() as db:
        db.add(
            MemoryClaimProjectionOutbox(
                tenant_id="t1",
                user_id="u1",
                memory_domain="simorgh",
                assertion_id=aids[0],
                target="qdrant",
                operation=ProjectionOp.DELETE.value,
                point_identity=aids[0],
                state=OutboxState.PENDING.value,
            )
        )
        db.commit()
    worker.deliver_once()
    assert _count(client, collection) == 0


def test_permanent_failure_dead_letters(env, monkeypatch):
    sm, _sink, _client, _collection = env
    _seed_active(sm, n=1)

    class _FailingSink:
        def upsert(self, **_):
            raise RuntimeError("qdrant down")

        def delete(self, **_):
            raise RuntimeError("qdrant down")

    # Small attempt bound so the test dead-letters quickly.
    monkeypatch.setenv("MEMORY_CLAIMS_MAX_ATTEMPTS", "2")
    worker = ClaimProjectionWorker(sm, sink=_FailingSink())
    # Deliver repeatedly; each failed attempt backs off, then dead-letters.
    for _ in range(6):
        with sm() as db:
            row = db.scalars(select(MemoryClaimProjectionOutbox)).first()
            if row.state == OutboxState.DEAD.value:
                break
            row.next_retry_at = None  # clear backoff so the next deliver retries now
            db.commit()
        worker.deliver_once()
    with sm() as db:
        row = db.scalars(select(MemoryClaimProjectionOutbox)).first()
        assert row.state == OutboxState.DEAD.value
        assert int(row.attempts) >= 2


def test_rebuild_from_postgres_after_total_qdrant_loss(env):
    sm, sink, client, collection = env
    _seed_active(sm, n=3)
    worker = ClaimProjectionWorker(sm, sink=sink)
    worker.deliver_once()
    assert _count(client, collection) == 3

    # Total Qdrant loss: drop and recreate the (empty) collection.
    client.delete_collection(collection_name=collection)
    sink._ensured = False
    sink.ensure_collection()
    assert _count(client, collection) == 0

    # The canonical claim in PostgreSQL is untouched — Qdrant was never the
    # authority. Rebuild the projection intents from PostgreSQL and redeliver.
    with sm() as db:
        active = db.scalar(
            select(func.count())
            .select_from(MemoryClaimAssertion)
            .where(MemoryClaimAssertion.effective_state == AssertionState.ACTIVE.value)
        )
        assert active == 3  # canonical survived the vector-store loss
        enqueued = rebuild_projection_from_postgres(db, scope=_SCOPE)
        db.commit()
    assert enqueued == 3
    worker.deliver_once()
    assert _count(client, collection) == 3  # projection rebuilt from canonical


def _seed_one(sm, *, state: str, source_id: str, embedded: bool = True) -> str:
    """Insert one assertion in ``state`` (ACTIVE ones get a pending UPSERT intent)."""
    jid = uuid.uuid4().hex
    aid = uuid.uuid4().hex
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
        db.add(
            MemoryClaimAssertion(
                assertion_id=aid,
                tenant_id="t1",
                user_id="u1",
                memory_domain="simorgh",
                job_id=jid,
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
                qualifiers={},
                trust_source="ai_inferred",
                effective_state=state,
                embedding=list(_VECTOR) if embedded else None,
                embedding_space_id="space-v1" if embedded else None,
            )
        )
        db.flush()
        if state == AssertionState.ACTIVE.value:
            db.add(
                MemoryClaimProjectionOutbox(
                    tenant_id="t1",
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
    return aid


def test_rebuild_does_not_resurrect_erased_or_superseded(env):
    # Correction 2 (Owner): a rebuild after total Qdrant loss re-derives the
    # projection ONLY from canonical ACTIVE claims. A superseded claim (embedding
    # retained, but no longer current) and an erased claim (content+embedding
    # redacted) must NEVER reappear as a vector point — otherwise a forgotten or
    # corrected fact would silently return through the derived store.
    sm, sink, client, collection = env
    active_a = _seed_one(sm, state=AssertionState.ACTIVE.value, source_id="sa")
    active_b = _seed_one(sm, state=AssertionState.ACTIVE.value, source_id="sb")
    superseded = _seed_one(sm, state=AssertionState.SUPERSEDED.value, source_id="ss", embedded=True)
    erased = _seed_one(sm, state=AssertionState.ERASED.value, source_id="se", embedded=False)

    worker = ClaimProjectionWorker(sm, sink=sink)
    worker.deliver_once()
    assert _count(client, collection) == 2  # only the two ACTIVE claims projected

    # Total Qdrant loss.
    client.delete_collection(collection_name=collection)
    sink._ensured = False
    sink.ensure_collection()
    assert _count(client, collection) == 0

    with sm() as db:
        enqueued = rebuild_projection_from_postgres(db, scope=_SCOPE)
        db.commit()
    assert enqueued == 2  # NOT 3 or 4 — superseded and erased are excluded
    worker.deliver_once()
    assert _count(client, collection) == 2

    def _present(aid: str) -> bool:
        pid = qdrant_point_id(tenant_id="t1", point_identity=aid)
        return bool(client.retrieve(collection_name=collection, ids=[pid]))

    assert _present(active_a) and _present(active_b)
    assert not _present(superseded), "superseded claim resurrected by rebuild"
    assert not _present(erased), "erased claim resurrected by rebuild"


# --- production-evidence blocker 4: projection external-side-effect race ---------
#
# The projection worker's external Qdrant write must never resurrect a point that a
# newer DELETE removed, even under lease expiry, reordered delivery, concurrent
# erasure/supersession, or a crash between the side effect and the commit. These
# run the real worker + real Qdrant and exercise each interleaving the Owner named.


def _enqueue(sm, aid, op) -> int:
    with sm() as db:
        row = MemoryClaimProjectionOutbox(
            tenant_id="t1",
            user_id="u1",
            memory_domain="simorgh",
            assertion_id=aid,
            target="qdrant",
            operation=op,
            point_identity=aid,
            state=OutboxState.PENDING.value,
        )
        db.add(row)
        db.commit()
        return int(row.id)


def _set_state(sm, aid, state) -> None:
    with sm() as db:
        row = db.get(MemoryClaimAssertion, aid)
        row.effective_state = state
        if state != AssertionState.ACTIVE.value:
            row.system_valid_to = datetime.now(timezone.utc)
        db.commit()


def _expire_lease(sm, outbox_id) -> None:
    with sm() as db:
        row = db.get(MemoryClaimProjectionOutbox, outbox_id)
        row.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        db.commit()


def _present(client, collection, aid) -> bool:
    pid = qdrant_point_id(tenant_id="t1", point_identity=aid)
    return bool(client.retrieve(collection_name=collection, ids=[pid]))


def test_stale_worker_after_lease_expiry_writes_nothing(env):
    """A worker whose lease expired and was reclaimed performs NO external write."""

    sm, sink, client, collection = env
    _seed_active(sm, n=1)
    outbox_id = _ids(sm)[0]

    w1 = ClaimProjectionWorker(sm, sink=sink, worker_id="w1")
    w2 = ClaimProjectionWorker(sm, sink=sink, worker_id="w2")
    # w1 claims the row (leases it), then its lease expires and w2 reclaims it.
    assert w1.claim_batch() == [outbox_id]
    _expire_lease(sm, outbox_id)
    assert w2.claim_batch() == [outbox_id]  # reclaimed by w2

    # The stale w1 now tries to deliver: it must write nothing to Qdrant.
    assert w1._deliver_one(outbox_id) is False
    assert _count(client, collection) == 0

    # w2 (the current lease holder) delivers exactly once.
    assert w2._deliver_one(outbox_id) is True
    assert _count(client, collection) == 1


def test_stale_upsert_after_delete_does_not_resurrect(env):
    """An older UPSERT delivered AFTER a newer DELETE must not resurrect the point."""

    sm, sink, client, collection = env
    [aid] = _seed_active(sm, n=1)
    upsert_id = next(iter(_ids(sm)))  # the seeded UPSERT (lowest id)
    # A later DELETE intent for the same point (a strictly higher outbox id).
    _set_state(sm, aid, AssertionState.ERASED.value)
    delete_id = _enqueue(sm, aid, ProjectionOp.DELETE.value)
    assert delete_id > upsert_id

    worker = ClaimProjectionWorker(sm, sink=sink, worker_id="w")
    # Deliver the NEWER delete first...
    worker.claim_batch()
    assert worker._deliver_one(delete_id) is True
    assert _count(client, collection) == 0
    # ...then the OLDER upsert: the monotonic cursor refuses it (no resurrection).
    assert worker._deliver_one(upsert_id) is True  # marked delivered (superseded)
    assert _count(client, collection) == 0
    assert not _present(client, collection, aid), "stale UPSERT resurrected an erased point"


def test_out_of_order_upsert_then_delete_converges_to_deleted(env):
    """The normal order (UPSERT then a later DELETE) converges to a deleted point."""

    sm, sink, client, collection = env
    [aid] = _seed_active(sm, n=1)
    upsert_id = next(iter(_ids(sm)))
    worker = ClaimProjectionWorker(sm, sink=sink, worker_id="w")
    worker.claim_batch()
    assert worker._deliver_one(upsert_id) is True
    assert _count(client, collection) == 1
    _set_state(sm, aid, AssertionState.SUPERSEDED.value)
    delete_id = _enqueue(sm, aid, ProjectionOp.DELETE.value)
    worker.claim_batch()
    assert worker._deliver_one(delete_id) is True
    assert _count(client, collection) == 0


def test_erasure_during_qdrant_call_enqueues_compensating_delete(env):
    """If the assertion is erased WHILE the UPSERT external call runs, a compensating
    DELETE is enqueued so the projection converges to deleted (blocker 4 point 4)."""

    sm, sink, client, collection = env
    [aid] = _seed_active(sm, n=1)
    upsert_id = next(iter(_ids(sm)))

    class _EraseDuringUpsert:
        """Flips the assertion to ERASED at the moment the external upsert runs."""

        def __init__(self, inner):
            self._inner = inner
            self._fired = False

        def upsert(self, **kw):
            if not self._fired:
                self._fired = True
                _set_state(sm, aid, AssertionState.ERASED.value)
            self._inner.upsert(**kw)

        def delete(self, **kw):
            self._inner.delete(**kw)

    worker = ClaimProjectionWorker(sm, sink=_EraseDuringUpsert(sink), worker_id="w")
    worker.claim_batch()
    assert worker._deliver_one(upsert_id) is True
    # A compensating DELETE intent must now exist (enqueued by the revalidation).
    with sm() as db:
        pending_deletes = db.scalars(
            select(MemoryClaimProjectionOutbox).where(
                MemoryClaimProjectionOutbox.operation == ProjectionOp.DELETE.value,
                MemoryClaimProjectionOutbox.state == OutboxState.PENDING.value,
            )
        ).all()
    assert pending_deletes, "no compensating DELETE enqueued after concurrent erasure"
    # Delivering it converges the projection to deleted — no lingering resurrected point.
    real_worker = ClaimProjectionWorker(sm, sink=sink, worker_id="w2")
    real_worker.claim_batch()
    for row_id in _ids(sm, state=OutboxState.PENDING.value):
        real_worker._deliver_one(row_id)
    assert _count(client, collection) == 0
    assert not _present(client, collection, aid)


def test_crash_before_side_effect_is_reclaimed_and_delivered_once(env):
    """A worker that leases but crashes before the Qdrant call is reclaimed, and the
    point is delivered exactly once (no loss, no duplicate)."""

    sm, sink, client, collection = env
    [aid] = _seed_active(sm, n=1)
    outbox_id = next(iter(_ids(sm)))
    crashed = ClaimProjectionWorker(sm, sink=sink, worker_id="crashed")
    assert crashed.claim_batch() == [outbox_id]
    # 'crash': the worker never delivers. Its lease expires and a live worker reclaims.
    _expire_lease(sm, outbox_id)
    live = ClaimProjectionWorker(sm, sink=sink, worker_id="live")
    assert live.claim_batch() == [outbox_id]
    assert live._deliver_one(outbox_id) is True
    assert _count(client, collection) == 1


def test_dlq_replay_does_not_resurrect_a_deleted_point(env):
    """Re-queuing an old UPSERT after a DELETE already applied cannot resurrect it."""

    sm, sink, client, collection = env
    [aid] = _seed_active(sm, n=1)
    upsert_id = next(iter(_ids(sm)))
    worker = ClaimProjectionWorker(sm, sink=sink, worker_id="w")
    worker.claim_batch()
    worker._deliver_one(upsert_id)
    assert _count(client, collection) == 1
    # Erase + deliver the DELETE (advances the per-point cursor past the upsert).
    _set_state(sm, aid, AssertionState.ERASED.value)
    delete_id = _enqueue(sm, aid, ProjectionOp.DELETE.value)
    worker.claim_batch()
    worker._deliver_one(delete_id)
    assert _count(client, collection) == 0
    # Replay the OLD upsert intent (reset it to PENDING, same low id): refused as stale.
    with sm() as db:
        row = db.get(MemoryClaimProjectionOutbox, upsert_id)
        row.state = OutboxState.PENDING.value
        row.lease_owner = None
        row.lease_expires_at = None
        db.commit()
    worker.claim_batch()
    worker._deliver_one(upsert_id)
    assert _count(client, collection) == 0
    assert not _present(client, collection, aid)


def _ids(sm, *, state=None):
    with sm() as db:
        q = select(MemoryClaimProjectionOutbox.id).order_by(MemoryClaimProjectionOutbox.id)
        if state is not None:
            q = q.where(MemoryClaimProjectionOutbox.state == state)
        return list(db.scalars(q).all())


def test_pinned_client_server_pair_emits_no_incompatibility_warning():
    # Correction 2 (Owner): the qdrant-client pin and the server image minor MUST
    # match so the client certifies the pairing. Constructing the client exactly as
    # the sink does must emit NO "incompatible ... version" UserWarning — and the
    # check is NEVER disabled with check_compatibility=False. This fails if someone
    # bumps one side of the pair without the other.
    import warnings

    from qdrant_client import QdrantClient

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        client = QdrantClient(url=_QDRANT_URL, timeout=15)
        client.get_collections()  # forces the lazy server-version handshake
    incompat = [
        str(w.message)
        for w in caught
        if "version" in str(w.message).lower() and "incompatible" in str(w.message).lower()
    ]
    assert not incompat, f"qdrant client/server pair is not certified-compatible: {incompat}"
