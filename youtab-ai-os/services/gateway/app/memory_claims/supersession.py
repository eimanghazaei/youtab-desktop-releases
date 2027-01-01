"""Persistence of authority decisions, lifecycle and immutable supersession
events (ADR-0068 SUP-2).

Every write here is append-only: supersession, reversal and retraction are new
rows, never mutations of an existing event. A reversal appends a ``REVERSES``
event that references the event it reverses; effective state is then the net of
the log, computed by :mod:`app.memory_claims.effective_state`. Every event
carries the authority decision that admitted it, so supersession can never occur
without a recorded Simorgh decision.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .authority import ActivationOutcome
from .effective_state import apply_effective_state
from .enums import (
    AssertionState,
    AuthorityDecision,
    SupersessionEventType,
)
from .models import (
    MemoryClaimAssertion,
    MemoryClaimAuthorityDecision,
    MemoryClaimLifecycleEvent,
    MemoryClaimSupersessionEvent,
)
from .scope import ClaimScope


def _now() -> datetime:
    return datetime.now(timezone.utc)


def current_active_for_slot(
    session: Session,
    *,
    tenant_id: str,
    slot_fingerprint: str,
    exclude_assertion_id: str | None = None,
) -> MemoryClaimAssertion | None:
    """The current ACTIVE assertion for a conflict slot, if any.

    Keyed on the slot (subject + predicate + qualifiers), so a differing value or
    polarity for the same slot is found as the competitor to reconcile.
    """

    query = select(MemoryClaimAssertion).where(
        MemoryClaimAssertion.tenant_id == tenant_id,
        MemoryClaimAssertion.slot_fingerprint == slot_fingerprint,
        MemoryClaimAssertion.effective_state == AssertionState.ACTIVE.value,
        MemoryClaimAssertion.system_valid_to.is_(None),
    )
    if exclude_assertion_id is not None:
        query = query.where(MemoryClaimAssertion.assertion_id != exclude_assertion_id)
    return session.scalars(query).first()


def record_authority_decision(
    session: Session,
    *,
    scope: ClaimScope,
    assertion_id: str,
    decision: AuthorityDecision,
    policy_epoch: str,
    basis: dict[str, Any] | None = None,
    trust_evaluation: dict[str, Any] | None = None,
) -> str:
    """Append one immutable Simorgh authority decision, return its id."""

    row = MemoryClaimAuthorityDecision(
        **scope.as_row_columns(),
        assertion_id=assertion_id,
        decision=decision.value,
        basis=basis,
        trust_evaluation=trust_evaluation,
        policy_epoch=policy_epoch,
        decided_by="simorgh",
    )
    session.add(row)
    session.flush()
    return row.decision_id


def record_lifecycle(
    session: Session,
    *,
    scope: ClaimScope,
    assertion_id: str,
    from_state: str | None,
    to_state: AssertionState,
    reason: str,
    authority_decision_id: str | None = None,
) -> None:
    session.add(
        MemoryClaimLifecycleEvent(
            **scope.as_row_columns(),
            assertion_id=assertion_id,
            from_state=from_state,
            to_state=to_state.value,
            reason=reason,
            authority_decision_id=authority_decision_id,
        )
    )


def append_supersedes(
    session: Session,
    *,
    scope: ClaimScope,
    superseding_assertion_id: str,
    superseded_assertion_id: str,
    authority_decision_id: str,
    valid_time_basis: dict[str, Any] | None = None,
    trust_basis: dict[str, Any] | None = None,
    evidence_strength: dict[str, Any] | None = None,
) -> str:
    row = MemoryClaimSupersessionEvent(
        **scope.as_row_columns(),
        event_type=SupersessionEventType.SUPERSEDES.value,
        superseded_assertion_id=superseded_assertion_id,
        superseding_assertion_id=superseding_assertion_id,
        authority_decision_id=authority_decision_id,
        valid_time_basis=valid_time_basis,
        trust_basis=trust_basis,
        evidence_strength=evidence_strength,
    )
    session.add(row)
    session.flush()
    return row.event_id


def append_retracts(
    session: Session,
    *,
    scope: ClaimScope,
    superseded_assertion_id: str,
    authority_decision_id: str,
    reason: dict[str, Any] | None = None,
) -> str:
    row = MemoryClaimSupersessionEvent(
        **scope.as_row_columns(),
        event_type=SupersessionEventType.RETRACTS.value,
        superseded_assertion_id=superseded_assertion_id,
        superseding_assertion_id=None,
        authority_decision_id=authority_decision_id,
        evidence_strength=reason,
    )
    session.add(row)
    session.flush()
    return row.event_id


def append_reverses(
    session: Session,
    *,
    scope: ClaimScope,
    reverses_event_id: str,
    superseded_assertion_id: str,
    authority_decision_id: str,
) -> str:
    """Append a REVERSES event; never mutate the reversed event."""

    row = MemoryClaimSupersessionEvent(
        **scope.as_row_columns(),
        event_type=SupersessionEventType.REVERSES.value,
        superseded_assertion_id=superseded_assertion_id,
        superseding_assertion_id=None,
        reverses_event_id=reverses_event_id,
        authority_decision_id=authority_decision_id,
    )
    session.add(row)
    session.flush()
    return row.event_id


def apply_activation(
    session: Session,
    *,
    scope: ClaimScope,
    assertion: MemoryClaimAssertion,
    outcome: ActivationOutcome,
    policy_epoch: str,
) -> None:
    """Realize an :class:`ActivationOutcome` as immutable rows and recompute the
    materialized effective state atomically (caller commits)."""

    if outcome.action == "reject":
        decision_id = record_authority_decision(
            session,
            scope=scope,
            assertion_id=assertion.assertion_id,
            decision=AuthorityDecision.REJECT,
            policy_epoch=policy_epoch,
            basis={"reason": outcome.reason},
            trust_evaluation=outcome.trust_evaluation,
        )
        record_lifecycle(
            session,
            scope=scope,
            assertion_id=assertion.assertion_id,
            from_state=AssertionState.VALIDATED.value,
            to_state=AssertionState.REJECTED,
            reason=outcome.reason,
            authority_decision_id=decision_id,
        )
        apply_effective_state(
            session, tenant_id=scope.tenant_id, assertion_id=assertion.assertion_id
        )
        return

    if outcome.action == "hold":
        # Validated but not activated; no authority decision, no state change
        # beyond VALIDATED. Recorded as a lifecycle note for observability.
        record_lifecycle(
            session,
            scope=scope,
            assertion_id=assertion.assertion_id,
            from_state=AssertionState.VALIDATED.value,
            to_state=AssertionState.VALIDATED,
            reason=outcome.reason,
        )
        return

    # action == "activate"
    decision_id = record_authority_decision(
        session,
        scope=scope,
        assertion_id=assertion.assertion_id,
        decision=AuthorityDecision.ACTIVATE,
        policy_epoch=policy_epoch,
        basis={"reason": outcome.reason},
        trust_evaluation=outcome.trust_evaluation,
    )
    record_lifecycle(
        session,
        scope=scope,
        assertion_id=assertion.assertion_id,
        from_state=AssertionState.VALIDATED.value,
        to_state=AssertionState.ACTIVE,
        reason=outcome.reason,
        authority_decision_id=decision_id,
    )

    if outcome.supersede_target_id is not None:
        supersede_decision_id = record_authority_decision(
            session,
            scope=scope,
            assertion_id=outcome.supersede_target_id,
            decision=AuthorityDecision.SUPERSEDE,
            policy_epoch=policy_epoch,
            basis={"reason": outcome.reason, "by": assertion.assertion_id},
            trust_evaluation=outcome.trust_evaluation,
        )
        append_supersedes(
            session,
            scope=scope,
            superseding_assertion_id=assertion.assertion_id,
            superseded_assertion_id=outcome.supersede_target_id,
            authority_decision_id=supersede_decision_id,
            trust_basis=outcome.trust_evaluation,
            valid_time_basis={"reason": outcome.reason},
        )
        record_lifecycle(
            session,
            scope=scope,
            assertion_id=outcome.supersede_target_id,
            from_state=AssertionState.ACTIVE.value,
            to_state=AssertionState.SUPERSEDED,
            reason=outcome.reason,
            authority_decision_id=supersede_decision_id,
        )
        apply_effective_state(
            session, tenant_id=scope.tenant_id, assertion_id=outcome.supersede_target_id
        )

    apply_effective_state(session, tenant_id=scope.tenant_id, assertion_id=assertion.assertion_id)


def retract(
    session: Session,
    *,
    scope: ClaimScope,
    assertion_id: str,
    policy_epoch: str,
    reason: str,
) -> str:
    """Retract an assertion (Simorgh authority). Append-only; returns event id."""

    decision_id = record_authority_decision(
        session,
        scope=scope,
        assertion_id=assertion_id,
        decision=AuthorityDecision.RETRACT,
        policy_epoch=policy_epoch,
        basis={"reason": reason},
    )
    event_id = append_retracts(
        session,
        scope=scope,
        superseded_assertion_id=assertion_id,
        authority_decision_id=decision_id,
        reason={"reason": reason},
    )
    record_lifecycle(
        session,
        scope=scope,
        assertion_id=assertion_id,
        from_state=AssertionState.ACTIVE.value,
        to_state=AssertionState.RETRACTED,
        reason=reason,
        authority_decision_id=decision_id,
    )
    apply_effective_state(session, tenant_id=scope.tenant_id, assertion_id=assertion_id)
    return event_id


def reverse(
    session: Session,
    *,
    scope: ClaimScope,
    event_id: str,
    policy_epoch: str,
    reason: str,
) -> str:
    """Reverse a prior supersession/retraction by appending a REVERSES event,
    then recompute effective state for the affected assertion(s)."""

    original = session.get(MemoryClaimSupersessionEvent, event_id)
    if original is None or original.tenant_id != scope.tenant_id:
        raise ValueError("cannot reverse an event outside the current scope")

    # Reversing a supersession/retraction restores the previously-superseded
    # assertion; the authority act is a re-affirmation of its activation. The
    # original ACTIVATE decision persists, so recomputing effective state after
    # the REVERSES event returns the assertion to ACTIVE.
    decision_id = record_authority_decision(
        session,
        scope=scope,
        assertion_id=original.superseded_assertion_id,
        decision=AuthorityDecision.ACTIVATE,
        policy_epoch=policy_epoch,
        basis={"reason": reason, "reverses": event_id},
    )
    new_event_id = append_reverses(
        session,
        scope=scope,
        reverses_event_id=event_id,
        superseded_assertion_id=original.superseded_assertion_id,
        authority_decision_id=decision_id,
    )
    # Recompute the assertion the original event affected, and the superseding one.
    apply_effective_state(
        session, tenant_id=scope.tenant_id, assertion_id=original.superseded_assertion_id
    )
    if original.superseding_assertion_id:
        apply_effective_state(
            session,
            tenant_id=scope.tenant_id,
            assertion_id=original.superseding_assertion_id,
        )
    return new_event_id
