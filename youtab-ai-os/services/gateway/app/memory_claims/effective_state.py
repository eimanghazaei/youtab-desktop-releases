"""The single canonical effective-state derivation rule (ADR-0068 §5.6/2.17).

Effective state is *derived* from immutable lifecycle, authority and
supersession events; the ``effective_state`` column on the assertion is a
materialized cache maintained atomically from the same events. Recall and every
projection consume this one rule, so they can never disagree, and
:func:`reconcile` recomputes from the event log to detect any drift.

Nothing here treats database insertion time, recency, similarity, confidence,
repetition or majority as truth — only the recorded events, net of reversals.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from .enums import AssertionState, AuthorityDecision, SupersessionEventType
from .models import (
    MemoryClaimAssertion,
    MemoryClaimAuthorityDecision,
    MemoryClaimSupersessionEvent,
)


@dataclass(frozen=True, slots=True)
class DerivationInputs:
    """The event facts that determine an assertion's effective state."""

    reached_validated: bool
    has_activate: bool
    has_reject: bool
    erased: bool
    active_supersedes_targeting: bool
    active_retracts_targeting: bool


def derive_effective_state(inputs: DerivationInputs) -> AssertionState:
    """The one rule. Precedence, strongest first:

    ERASED > RETRACTED > SUPERSEDED > ACTIVE > REJECTED > VALIDATED > EXTRACTED.
    """

    if inputs.erased:
        return AssertionState.ERASED
    if inputs.active_retracts_targeting:
        return AssertionState.RETRACTED
    if inputs.active_supersedes_targeting:
        return AssertionState.SUPERSEDED
    if inputs.has_activate:
        return AssertionState.ACTIVE
    if inputs.has_reject:
        return AssertionState.REJECTED
    if inputs.reached_validated:
        return AssertionState.VALIDATED
    return AssertionState.EXTRACTED


def _active_supersession_targets(
    session: Session, *, tenant_id: str, assertion_id: str
) -> tuple[bool, bool]:
    """Whether a live (non-reversed) SUPERSEDES/RETRACTS event targets an
    assertion.

    A ``REVERSES`` event nullifies the event it references, so an event is live
    only if no reversal points at it. This is how "a reversal appends, never
    mutates" still yields the right current state.
    """

    events = session.scalars(
        select(MemoryClaimSupersessionEvent).where(
            MemoryClaimSupersessionEvent.tenant_id == tenant_id,
        )
    ).all()
    reversed_ids = {
        event.reverses_event_id
        for event in events
        if event.event_type == SupersessionEventType.REVERSES.value
        and event.reverses_event_id is not None
    }
    supersedes = any(
        event.event_type == SupersessionEventType.SUPERSEDES.value
        and event.superseded_assertion_id == assertion_id
        and event.event_id not in reversed_ids
        for event in events
    )
    retracts = any(
        event.event_type == SupersessionEventType.RETRACTS.value
        and event.superseded_assertion_id == assertion_id
        and event.event_id not in reversed_ids
        for event in events
    )
    return supersedes, retracts


def recompute_effective_state(
    session: Session, *, tenant_id: str, assertion_id: str
) -> AssertionState:
    """Derive an assertion's effective state from its event log."""

    decisions = session.scalars(
        select(MemoryClaimAuthorityDecision).where(
            MemoryClaimAuthorityDecision.tenant_id == tenant_id,
            MemoryClaimAuthorityDecision.assertion_id == assertion_id,
        )
    ).all()
    verbs = {decision.decision for decision in decisions}
    supersedes, retracts = _active_supersession_targets(
        session, tenant_id=tenant_id, assertion_id=assertion_id
    )
    assertion = session.get(MemoryClaimAssertion, assertion_id)
    reached_validated = assertion is not None and assertion.effective_state in {
        AssertionState.VALIDATED.value,
        AssertionState.ACTIVE.value,
        AssertionState.SUPERSEDED.value,
    }
    return derive_effective_state(
        DerivationInputs(
            reached_validated=reached_validated or AuthorityDecision.ACTIVATE.value in verbs,
            has_activate=AuthorityDecision.ACTIVATE.value in verbs,
            has_reject=AuthorityDecision.REJECT.value in verbs,
            erased=AuthorityDecision.ERASE.value in verbs,
            active_supersedes_targeting=supersedes,
            active_retracts_targeting=retracts,
        )
    )


def apply_effective_state(session: Session, *, tenant_id: str, assertion_id: str) -> AssertionState:
    """Recompute and write the materialized ``effective_state`` atomically.

    Called inside the same transaction that appended the events, so the cache is
    never observed out of step with the log.
    """

    state = recompute_effective_state(session, tenant_id=tenant_id, assertion_id=assertion_id)
    assertion = session.get(MemoryClaimAssertion, assertion_id)
    if assertion is not None:
        assertion.effective_state = state.value
    return state


def reconcile(session: Session, *, tenant_id: str) -> list[str]:
    """Return the ids of assertions whose materialized state disagrees with the
    derived rule. An empty list is the healthy state; a non-empty list is a bug
    to alarm on, never to paper over."""

    mismatches: list[str] = []
    assertions = session.scalars(
        select(MemoryClaimAssertion).where(
            MemoryClaimAssertion.tenant_id == tenant_id,
            MemoryClaimAssertion.system_valid_to.is_(None),
        )
    ).all()
    for assertion in assertions:
        derived = recompute_effective_state(
            session, tenant_id=tenant_id, assertion_id=assertion.assertion_id
        )
        if derived.value != assertion.effective_state:
            mismatches.append(assertion.assertion_id)
    return mismatches
