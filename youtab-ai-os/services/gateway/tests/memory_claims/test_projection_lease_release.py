"""A projection intent deferred for its embedding must release its lease.

Regression for a latency defect the real-component campaign surfaced: when the
projection worker leaves an UPSERT PENDING because the assertion's embedding is not
ready yet, it must clear the lease so the intent is re-claimable at ``next_retry_at``
(a few seconds) — not locked out for the full ``lease_seconds`` window. SQLite-fast
so it runs in the ordinary suite (the real-component campaign is Qdrant/fastembed
gated).
"""

from __future__ import annotations

import uuid

from app.memory_claims.enums import AssertionState, JobState, OutboxState, ProjectionOp
from app.memory_claims.models import (
    MemoryClaimAssertion,
    MemoryClaimExtractionJob,
    MemoryClaimProjectionOutbox,
)
from app.memory_claims.projection import ClaimProjectionWorker


class _Sink:
    def upsert(self, **_):  # pragma: no cover - never reached (embedding not ready)
        raise AssertionError("must not upsert before the embedding exists")

    def delete(self, **_):  # pragma: no cover
        raise AssertionError("must not delete")


def _seed_unembedded_upsert(session) -> int:
    jid, aid = uuid.uuid4().hex, uuid.uuid4().hex
    session.add(
        MemoryClaimExtractionJob(
            job_id=jid,
            tenant_id="t1",
            user_id="u1",
            memory_domain="simorgh",
            source_memory_id="s1",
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
    session.flush()
    session.add(
        MemoryClaimAssertion(
            assertion_id=aid,
            tenant_id="t1",
            user_id="u1",
            memory_domain="simorgh",
            job_id=jid,
            source_memory_id="s1",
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
            embedding=None,  # not embedded yet
            embedding_space_id=None,
        )
    )
    session.flush()
    row = MemoryClaimProjectionOutbox(
        tenant_id="t1",
        user_id="u1",
        memory_domain="simorgh",
        assertion_id=aid,
        target="qdrant",
        operation=ProjectionOp.UPSERT.value,
        point_identity=aid,
        state=OutboxState.PENDING.value,
    )
    session.add(row)
    session.commit()
    return int(row.id)


def test_embedding_wait_releases_the_lease(claims_session_factory, claims_session, monkeypatch):
    monkeypatch.setenv("MEMORY_CLAIMS_LEASE_SECONDS", "300")  # a long lease
    outbox_id = _seed_unembedded_upsert(claims_session)

    worker = ClaimProjectionWorker(claims_session_factory, sink=_Sink(), worker_id="w")
    assert worker.claim_batch() == [outbox_id]  # leases it (300s out)
    assert worker._deliver_one(outbox_id) is False  # embedding not ready -> defer

    claims_session.expire_all()
    row = claims_session.get(MemoryClaimProjectionOutbox, outbox_id)
    assert row.state == OutboxState.PENDING.value
    assert row.next_retry_at is not None
    # The lease was RELEASED — otherwise the 300s lease would block re-claim.
    assert row.lease_owner is None and row.lease_expires_at is None

    # Re-claimable once the (short) backoff is due — not after the 300s lease.
    row.next_retry_at = None
    claims_session.commit()
    assert worker.claim_batch() == [outbox_id]
