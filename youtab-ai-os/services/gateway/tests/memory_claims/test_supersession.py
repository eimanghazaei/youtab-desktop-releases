"""Immutable, trust/valid-time-aware supersession, retraction and reversal
(ADR-0068 SUP-2, §2.13/2.14/ND-12)."""

from __future__ import annotations

from sqlalchemy import func, select

from app.memory_claims.effective_state import reconcile
from app.memory_claims.enums import AssertionState, SupersessionEventType
from app.memory_claims.extraction.worker import ExtractionWorker
from app.memory_claims.models import (
    MemoryClaimAssertion,
    MemoryClaimSupersessionEvent,
)
from app.memory_claims.scope import ClaimScope
from app.memory_claims.supersession import retract, reverse

from _fakes import FakeExtractor, FakeLoader, candidates, grounded, seed_job

SCOPE = ClaimScope(tenant_id="t1", user_id="u1")
OFFICE_SRC = (
    "In 2024 the user works in the Munich office. In 2025 the user works in the Berlin office."
)


def _run(factory, extractor, content):
    ExtractionWorker(
        factory, extractor=extractor, source_loader=FakeLoader(content), worker_id="w1"
    ).run_once()


def test_later_valid_time_supersedes_and_is_immutable(claims_session_factory, claims_session):
    # First job: office = Munich, valid 2024.
    seed_job(claims_session, source_id="m1", content=OFFICE_SRC)
    _run(
        claims_session_factory,
        FakeExtractor(
            candidates(
                grounded(
                    "user",
                    "works_in",
                    "Munich office",
                    "In 2024 the user works in the Munich office",
                    object_type="entity",
                    valid_from="2024-01-01",
                )
            )
        ),
        OFFICE_SRC,
    )
    # Second job: office = Berlin, valid 2025 -> supersedes the earlier one.
    seed_job(claims_session, source_id="m2", content=OFFICE_SRC)
    _run(
        claims_session_factory,
        FakeExtractor(
            candidates(
                grounded(
                    "user",
                    "works_in",
                    "Berlin office",
                    "In 2025 the user works in the Berlin office",
                    object_type="entity",
                    valid_from="2025-01-01",
                )
            )
        ),
        OFFICE_SRC,
    )
    claims_session.expire_all()
    rows = {r.object_value: r for r in claims_session.scalars(select(MemoryClaimAssertion)).all()}
    assert rows["Munich office"].effective_state == AssertionState.SUPERSEDED.value
    assert rows["Berlin office"].effective_state == AssertionState.ACTIVE.value

    events = claims_session.scalars(select(MemoryClaimSupersessionEvent)).all()
    supersedes = [e for e in events if e.event_type == SupersessionEventType.SUPERSEDES.value]
    assert len(supersedes) == 1
    assert supersedes[0].superseded_assertion_id == rows["Munich office"].assertion_id
    assert supersedes[0].superseding_assertion_id == rows["Berlin office"].assertion_id
    # Every supersession event carries an authority decision.
    assert supersedes[0].authority_decision_id

    # State is consistent with the derivation rule.
    assert reconcile(claims_session, tenant_id="t1") == []


def test_retract_then_reverse_restores_and_appends(claims_session_factory, claims_session):
    src = "The user speaks German."
    seed_job(claims_session, source_id="m1", content=src)
    _run(
        claims_session_factory,
        FakeExtractor(candidates(grounded("user", "speaks", "German", "The user speaks German"))),
        src,
    )
    claims_session.expire_all()
    assertion = claims_session.scalars(select(MemoryClaimAssertion)).one()
    assert assertion.effective_state == AssertionState.ACTIVE.value

    # Retract (Simorgh authority).
    retract(
        claims_session,
        scope=SCOPE,
        assertion_id=assertion.assertion_id,
        policy_epoch="e1",
        reason="user asked to forget",
    )
    claims_session.commit()
    claims_session.expire_all()
    assert (
        claims_session.get(MemoryClaimAssertion, assertion.assertion_id).effective_state
        == AssertionState.RETRACTED.value
    )
    retract_event = claims_session.scalars(
        select(MemoryClaimSupersessionEvent).where(
            MemoryClaimSupersessionEvent.event_type == SupersessionEventType.RETRACTS.value
        )
    ).one()
    events_before = claims_session.scalar(
        select(func.count()).select_from(MemoryClaimSupersessionEvent)
    )

    # Reverse the retraction -> assertion restored, a REVERSES event appended,
    # the RETRACTS event unchanged (append-only).
    reverse(
        claims_session,
        scope=SCOPE,
        event_id=retract_event.event_id,
        policy_epoch="e2",
        reason="undo",
    )
    claims_session.commit()
    claims_session.expire_all()
    assert (
        claims_session.get(MemoryClaimAssertion, assertion.assertion_id).effective_state
        == AssertionState.ACTIVE.value
    )
    events_after = claims_session.scalar(
        select(func.count()).select_from(MemoryClaimSupersessionEvent)
    )
    assert events_after == events_before + 1
    # The original retract event was not mutated.
    still = claims_session.get(MemoryClaimSupersessionEvent, retract_event.event_id)
    assert still.event_type == SupersessionEventType.RETRACTS.value
    assert still.reverses_event_id is None
    assert reconcile(claims_session, tenant_id="t1") == []
