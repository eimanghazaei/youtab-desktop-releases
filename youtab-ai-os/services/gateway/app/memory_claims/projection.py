"""Projection-outbox consumer: ACTIVE assertions -> Qdrant (ADR-0068 §5.7/2.8).

Delivery is at-least-once and converges idempotently on a deterministic point
identity (the assertion id). Only effectively ACTIVE assertions are upserted;
superseded/retracted/erased assertions produce a DELETE that removes the point.
An UPSERT whose assertion has no embedding yet is left PENDING (the deferred
embedding worker fills it first), so a point is never written without a vector.

Qdrant/Graph are rebuildable projections and never an authority. The sink is
injected; the default binding targets the canonical Qdrant client
(:class:`QdrantClaimSink`), a **separate collection** from canonical Memory, and
is only ever built when projection is enabled (default OFF). Because Qdrant is a
projection, it can always be rebuilt from PostgreSQL
(:func:`rebuild_projection_from_postgres`) and is never read as an authority. A
transient sink failure retries with bounded backoff; a permanently failing intent
is dead-lettered (state DEAD) rather than retried forever.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Protocol

from sqlalchemy import and_, or_, select

from . import config
from .enums import AssertionState, OutboxState, ProjectionOp, ProjectionTarget
from .models import (
    MemoryClaimAssertion,
    MemoryClaimProjectionOutbox,
    MemoryClaimProjectionState,
)
from .scope import ClaimScope

logger = logging.getLogger(__name__)

#: Namespace for deriving a Qdrant point id from a claim's scoped point identity.
#: A UUID5 keeps the id deterministic (idempotent upsert) and a valid Qdrant point
#: id, and folds the tenant scope in so two tenants can never collide on a point.
_POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "youtab:adr-0068:memory-claims:qdrant")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def qdrant_point_id(*, tenant_id: str, point_identity: str) -> str:
    """Deterministic, tenant-scoped Qdrant point id (a canonical UUID string).

    Deterministic so an upsert is idempotent; tenant-scoped so a shared collection
    can never collide two tenants' points on the same identity.
    """

    return str(uuid.uuid5(_POINT_NAMESPACE, f"{tenant_id}\x1f{point_identity}"))


class ProjectionSink(Protocol):
    def upsert(self, *, point_id: str, vector: list[float], payload: dict) -> None: ...
    def delete(self, *, point_id: str) -> None: ...


class ClaimProjectionWorker:
    def __init__(self, session_factory, *, sink: ProjectionSink, worker_id: str | None = None):
        self._session_factory = session_factory
        self._sink = sink
        self._worker_id = worker_id or f"claim-proj-{uuid.uuid4().hex[:8]}"

    def claim_batch(self, limit: int = 32) -> list[int]:
        now = _now()
        lease = config.limits().lease_seconds
        with self._session_factory() as db:
            query = (
                select(MemoryClaimProjectionOutbox)
                .where(
                    and_(
                        MemoryClaimProjectionOutbox.state == OutboxState.PENDING.value,
                        or_(
                            MemoryClaimProjectionOutbox.next_retry_at.is_(None),
                            MemoryClaimProjectionOutbox.next_retry_at <= now,
                        ),
                        # Respect an active lease: a row a live worker is delivering
                        # (unexpired lease) is not re-claimed; a crashed worker's
                        # leased row is reclaimed once its lease expires. Delivery is
                        # idempotent, but this avoids redundant concurrent delivery.
                        or_(
                            MemoryClaimProjectionOutbox.lease_expires_at.is_(None),
                            MemoryClaimProjectionOutbox.lease_expires_at <= now,
                        ),
                    )
                )
                .order_by(MemoryClaimProjectionOutbox.id)
                .limit(limit)
            )
            if db.bind.dialect.name == "postgresql":
                query = query.with_for_update(skip_locked=True)
            rows = db.scalars(query).all()
            ids = []
            for row in rows:
                row.lease_owner = self._worker_id
                row.lease_expires_at = now + timedelta(seconds=lease)
                ids.append(row.id)
            db.commit()
            return ids

    def deliver_once(self, limit: int = 32) -> int:
        """Deliver up to ``limit`` pending intents. Returns the count delivered.

        Respects the projection feature flag: when off, nothing is delivered and
        intents remain durable for later.
        """

        if not config.projection_enabled():
            return 0
        delivered = 0
        for outbox_id in self.claim_batch(limit):
            if self._deliver_one(outbox_id):
                delivered += 1
        return delivered

    def _lease_held(self, row, now: datetime) -> bool:
        """True only if THIS worker still holds an unexpired lease on a PENDING row.

        A worker whose lease has expired (and whose row a newer worker may have
        reclaimed) must perform NO external write — otherwise a stale UPSERT could
        land after a newer DELETE and resurrect the point (production-evidence
        blocker 4). Checked under the outbox row's FOR UPDATE lock, so it is atomic
        against a concurrent reclaim.
        """

        if row.state != OutboxState.PENDING.value or row.lease_owner != self._worker_id:
            return False
        expires = row.lease_expires_at
        if expires is None:
            return False
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        return bool(expires > now)

    def _lock_projection_state(
        self, db, *, point_id, tenant_id, user_id, workspace_id
    ) -> MemoryClaimProjectionState:
        """Fetch (creating if absent) the per-point delivery cursor under FOR UPDATE.

        The lock is held for the remainder of the delivery transaction — including
        the external Qdrant call — so every delivery for one point is serialized
        (different points lock different rows and proceed concurrently). This is
        what makes the monotonic ``last_applied_seq`` a true ordering: two writes to
        the same point can never execute their external side effects out of order.
        """

        lock = db.bind is not None and db.bind.dialect.name == "postgresql"
        if lock:
            # INSERT-if-absent then lock, so two workers racing a brand-new point do
            # not both try to INSERT the same primary key.
            from sqlalchemy.dialects.postgresql import insert as pg_insert

            db.execute(
                pg_insert(MemoryClaimProjectionState)
                .values(
                    point_id=point_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    workspace_id=workspace_id,
                    last_applied_seq=0,
                    last_op=ProjectionOp.UPSERT.value,
                )
                .on_conflict_do_nothing(index_elements=["point_id"])
            )
            state = db.get(MemoryClaimProjectionState, point_id, with_for_update=True)
            assert state is not None  # just inserted-or-existing
            return state
        state = db.get(MemoryClaimProjectionState, point_id)
        if state is None:
            state = MemoryClaimProjectionState(
                point_id=point_id,
                tenant_id=tenant_id,
                user_id=user_id,
                workspace_id=workspace_id,
                last_applied_seq=0,
                last_op=ProjectionOp.UPSERT.value,
            )
            db.add(state)
            db.flush()
        return state

    def _deliver_one(self, outbox_id: int) -> bool:
        with self._session_factory() as db:
            now = _now()
            lock = db.bind is not None and db.bind.dialect.name == "postgresql"
            row = db.get(MemoryClaimProjectionOutbox, outbox_id, with_for_update=lock)
            if row is None or row.state != OutboxState.PENDING.value:
                return False
            # Stale-worker guard: only the worker still holding an unexpired lease
            # may perform the external write (blocker 4). A reclaimed/expired worker
            # writes nothing.
            if not self._lease_held(row, now):
                return False

            assertion = db.get(MemoryClaimAssertion, row.assertion_id)
            point_id = qdrant_point_id(tenant_id=row.tenant_id, point_identity=row.point_identity)

            # Resolve the operation. A DELETE intent, a missing assertion, or an
            # assertion no longer ACTIVE all converge the projection to a delete.
            is_delete = row.operation == ProjectionOp.DELETE.value or assertion is None
            if not is_delete and assertion.effective_state != AssertionState.ACTIVE.value:
                is_delete = True
            if not is_delete and assertion.embedding is None:
                # Wait for the deferred embedding; leave PENDING and back off — but
                # RELEASE the lease, so the intent is re-claimable at next_retry_at
                # (a few seconds) rather than being locked out for the full
                # lease_seconds. Without this, a just-activated claim whose embedding
                # is still in flight would not project for up to a full lease window.
                row.next_retry_at = _now() + timedelta(seconds=5)
                row.lease_owner = None
                row.lease_expires_at = None
                db.commit()
                return False
            op = ProjectionOp.DELETE.value if is_delete else ProjectionOp.UPSERT.value

            # Monotonic per-point guard, held across the external call.
            state = self._lock_projection_state(
                db,
                point_id=point_id,
                tenant_id=row.tenant_id,
                user_id=row.user_id,
                workspace_id=row.workspace_id,
            )
            if int(row.id) < int(state.last_applied_seq):
                # A strictly-later intent already applied to this point; this one is
                # stale. Mark it delivered (superseded) WITHOUT touching Qdrant, so
                # an old UPSERT can never resurrect a point a newer DELETE removed.
                row.state = OutboxState.DELIVERED.value
                row.delivered_at = now
                row.lease_owner = None
                row.lease_expires_at = None
                db.commit()
                return True

            try:
                if is_delete:
                    self._sink.delete(point_id=point_id)
                else:
                    self._sink.upsert(
                        point_id=point_id,
                        vector=list(assertion.embedding),
                        payload={
                            "assertion_id": assertion.assertion_id,
                            "tenant_id": assertion.tenant_id,
                            "user_id": assertion.user_id,
                            "workspace_id": assertion.workspace_id,
                            "memory_domain": assertion.memory_domain,
                            "subject": assertion.subject,
                            "predicate": assertion.predicate,
                        },
                    )
            except Exception as error:  # noqa: BLE001 - transient sink failure retries
                row.attempts = int(row.attempts) + 1
                row.last_error = str(error)
                row.lease_owner = None
                row.lease_expires_at = None
                if int(row.attempts) >= int(config.limits().max_attempts):
                    # Dead-letter: a permanently failing intent is parked, not
                    # retried forever. Qdrant is a projection, so a DEAD row can be
                    # replayed by re-enqueuing from PostgreSQL after the fault is
                    # fixed; it never blocks or corrupts the canonical claim.
                    row.state = OutboxState.DEAD.value
                    logger.error(
                        "memory_claims: projection intent %s dead-lettered after %s attempts: %s",
                        outbox_id,
                        row.attempts,
                        error,
                    )
                else:
                    row.next_retry_at = _now() + timedelta(
                        seconds=min(600, 5 * (2 ** int(row.attempts)))
                    )
                db.commit()
                return False

            # External op succeeded: advance the monotonic cursor and finalize.
            state.last_applied_seq = int(row.id)
            state.last_op = op
            state.updated_at = now
            row.state = OutboxState.DELIVERED.value
            row.delivered_at = now
            row.lease_owner = None
            row.lease_expires_at = None

            # Post-delivery revalidation + compensation (blocker 4): if the assertion
            # changed to non-ACTIVE during the UPSERT external call, enqueue a
            # compensating DELETE (a higher outbox id, so it wins and cannot be
            # skipped as stale), converging the projection even if the state-change
            # path enqueued nothing. A column-level read bypasses the identity map so
            # it reflects a concurrent erasure committed during the external call.
            if not is_delete:
                fresh = db.execute(
                    select(
                        MemoryClaimAssertion.effective_state,
                        MemoryClaimAssertion.system_valid_to,
                    ).where(
                        MemoryClaimAssertion.assertion_id == row.assertion_id,
                        MemoryClaimAssertion.tenant_id == row.tenant_id,
                    )
                ).one_or_none()
                if fresh is None or fresh[0] != AssertionState.ACTIVE.value or fresh[1] is not None:
                    db.add(
                        MemoryClaimProjectionOutbox(
                            tenant_id=row.tenant_id,
                            user_id=row.user_id,
                            workspace_id=row.workspace_id,
                            agent_id=row.agent_id,
                            memory_domain=row.memory_domain,
                            assertion_id=row.assertion_id,
                            target=row.target,
                            operation=ProjectionOp.DELETE.value,
                            point_identity=row.point_identity,
                            embedding_space_id=row.embedding_space_id,
                            state=OutboxState.PENDING.value,
                        )
                    )
            db.commit()
            return True


# --- real Qdrant sink binding (default OFF; separate collection) ---------------


class QdrantClaimSink:
    """A real :class:`ProjectionSink` over the canonical Qdrant client.

    Writes to a **dedicated collection** (never the canonical Memory collections),
    so the claim projection is physically separate and can be rebuilt or dropped
    without touching Memory. Upsert is idempotent on the deterministic point id;
    delete is convergent (removing an absent point is a no-op). Qdrant is a
    projection only — nothing here is ever read back as an authority.
    """

    def __init__(self, client, *, collection: str, vector_size: int):
        self._client = client
        self._collection = collection
        self._vector_size = int(vector_size)
        self._ensured = False

    def ensure_collection(self) -> None:
        """Create the claim collection if absent (idempotent, startup concern)."""

        from qdrant_client.models import Distance, VectorParams

        listing = self._client.get_collections()
        existing = {item.name for item in listing.collections}
        if self._collection not in existing:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._vector_size, distance=Distance.COSINE),
            )
        self._ensured = True

    def upsert(self, *, point_id: str, vector: list[float], payload: dict) -> None:
        from qdrant_client.models import PointStruct

        if not self._ensured:
            self.ensure_collection()
        self._client.upsert(
            collection_name=self._collection,
            points=[PointStruct(id=point_id, vector=list(vector), payload=payload)],
        )

    def delete(self, *, point_id: str) -> None:
        from qdrant_client.models import PointIdsList

        if not self._ensured:
            self.ensure_collection()
        self._client.delete(
            collection_name=self._collection,
            points_selector=PointIdsList(points=[point_id]),
        )


def build_qdrant_claim_sink() -> QdrantClaimSink | None:
    """Build the production Qdrant claim sink, or ``None`` when projection is OFF.

    Default OFF: with ``MEMORY_CLAIMS_PROJECTION_ENABLED`` unset this returns
    ``None`` and no Qdrant client is constructed, so deploying the worker before
    the feature is activated performs no projection and touches no vector store.
    """

    if not config.projection_enabled():
        return None
    from app.core.settings import get_settings
    from app.memory.config import get_memory_config
    from qdrant_client import QdrantClient

    settings = get_settings()
    memory_config = get_memory_config()
    collection = getattr(settings, "qdrant_collection_memory_claims", None) or "memory_claims"
    client = QdrantClient(url=settings.qdrant_url, timeout=30)
    sink = QdrantClaimSink(client, collection=collection, vector_size=memory_config.embedding_dim)
    sink.ensure_collection()
    return sink


def rebuild_projection_from_postgres(session, *, scope: ClaimScope, batch: int = 500) -> int:
    """Re-enqueue an UPSERT intent for every ACTIVE embedded assertion in scope.

    PostgreSQL is canonical; Qdrant is a rebuildable projection. After a Qdrant
    loss, dead-letter, or reindex, this re-derives the projection intents from the
    canonical claim store. Delivery is idempotent on the deterministic point id, so
    re-running converges without duplicating points. Returns the number of intents
    enqueued. The caller commits.
    """

    enqueued = 0
    rows = session.scalars(
        select(MemoryClaimAssertion).where(
            MemoryClaimAssertion.tenant_id == scope.tenant_id,
            MemoryClaimAssertion.effective_state == AssertionState.ACTIVE.value,
            MemoryClaimAssertion.system_valid_to.is_(None),
            MemoryClaimAssertion.embedding.isnot(None),
        )
    ).all()
    for assertion in rows:
        session.add(
            MemoryClaimProjectionOutbox(
                tenant_id=assertion.tenant_id,
                user_id=assertion.user_id,
                workspace_id=assertion.workspace_id,
                agent_id=assertion.agent_id,
                memory_domain=assertion.memory_domain,
                assertion_id=assertion.assertion_id,
                target=ProjectionTarget.QDRANT.value,
                operation=ProjectionOp.UPSERT.value,
                point_identity=assertion.assertion_id,
                embedding_space_id=assertion.embedding_space_id,
                state=OutboxState.PENDING.value,
            )
        )
        enqueued += 1
        if enqueued % batch == 0:
            session.flush()
    return enqueued
