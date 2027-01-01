"""WP-13E real-PostgreSQL proofs for the federation sync/lineage ledger.

Proves durable idempotency, dedup, lineage-based loop prevention (survives a
process restart because it reads persisted lineage, not an in-memory set),
crash-safe resume, and retry accounting. Runs in the Backend tests CI job.
"""

from __future__ import annotations

import os

import pytest
from app.db.database import SessionLocal, engine
from app.db.knowledge_models import KnowledgeSyncEventRow
from app.knowledge.domains import DomainOwnerType, KnowledgeDomainScope
from app.knowledge.sync_ledger import (
    PostgresSyncLedger,
    PropagationOutcome,
    SyncEvent,
    derive_event_id,
)
from sqlalchemy import delete

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql" or os.environ.get("CI", "").lower() != "true",
    reason="WP-13E sync-ledger proofs require real PostgreSQL under CI",
)


@pytest.fixture(autouse=True)
def _clean():
    KnowledgeSyncEventRow.__table__.create(engine, checkfirst=True)
    with SessionLocal() as db:
        db.execute(delete(KnowledgeSyncEventRow))
        db.commit()
    yield


def _ledger():
    return PostgresSyncLedger(
        principal=KnowledgeDomainScope(
            owner_type=DomainOwnerType.AGENT, tenant_id="t1", agent_id="A"
        ),
        session_factory=SessionLocal,
    )


def _event(origin, current, *, lineage=(), tenant="t1", sid="s1", h="h1"):
    return SyncEvent(
        event_id=derive_event_id(origin, sid, h),
        origin_domain_id=origin,
        current_domain_id=current,
        source_hash=h,
        tenant_id=tenant,
        lineage=lineage,
    )


def test_idempotent_and_dedup():
    lg = _ledger()
    ev = _event("A", "A")
    r1 = lg.begin_propagation(ev, "B")
    assert r1.outcome is PropagationOutcome.APPLIED
    lg.complete_propagation(r1.idempotency_key)
    assert lg.already_applied(ev.event_id, "B") is True
    # re-delivering the same effect is a no-op (idempotent)
    r2 = lg.begin_propagation(ev, "B")
    assert r2.outcome is PropagationOutcome.DUPLICATE


def test_loop_prevention_durable():
    lg = _ledger()
    # A shared item already traversed A -> Simorgh -> B; propagating back to A loops.
    ev = _event("A", "B", lineage=("A", "Simorgh"))
    assert lg.would_loop(ev, "A") is True
    r = lg.begin_propagation(ev, "A")
    assert r.outcome is PropagationOutcome.LOOPED
    # ... and to Simorgh (already in lineage) also loops
    assert lg.begin_propagation(ev, "Simorgh").outcome is PropagationOutcome.LOOPED
    # forward to a fresh domain C is allowed
    assert lg.begin_propagation(ev, "C").outcome is PropagationOutcome.APPLIED


def test_crash_safe_resume():
    lg = _ledger()
    ev = _event("A", "A")
    r = lg.begin_propagation(ev, "B")  # pending, effect not completed (simulated crash)
    assert r.outcome is PropagationOutcome.APPLIED
    pending = lg.resume_incomplete("t1")
    assert any(p["current_domain_id"] == "B" and p["state"] == "pending" for p in pending)
    # resume completes it; re-driving is safe (idempotency key stable)
    lg.complete_propagation(r.idempotency_key)
    assert lg.resume_incomplete("t1") == []
    assert lg.already_applied(ev.event_id, "B") is True


def test_mark_failed_increments_retry_and_resumes():
    lg = _ledger()
    ev = _event("A", "A")
    r = lg.begin_propagation(ev, "B")
    lg.mark_failed(r.idempotency_key)
    resumed = lg.resume_incomplete("t1")
    assert len(resumed) == 1
    assert resumed[0]["state"] == "failed"
    assert resumed[0]["retry_count"] == 1


def test_lineage_recorded():
    lg = _ledger()
    ev = _event("A", "Simorgh", lineage=("A",))
    lg.begin_propagation(ev, "B")
    lineage = lg.lineage_for(ev.event_id, "B")
    # lineage of the row = prior lineage + the domain it came from (current)
    assert lineage == ["A", "Simorgh"]
