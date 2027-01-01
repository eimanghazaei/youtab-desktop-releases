"""The claim-state mutation surface — the single Simorgh authority boundary.

Only Simorgh, through MemoryBus and the canonical authority policy, may activate,
supersede, retract, share or erase claim state. The extraction worker is
Simorgh's asynchronous arm for activation; this module is the synchronous surface
a MemoryBus method or an authorized admin path calls for correction, reversal and
erasure. Every function delegates to the append-only primitives so no mutation
bypasses the immutable event log.

An Engine never calls these. Callers pass an already-scoped session; the caller
owns the transaction so a correction and its audit commit together.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from .erasure import ErasureReport, erase_source
from .scope import ClaimScope
from .supersession import retract as _retract
from .supersession import reverse as _reverse


def retract_claim(
    session: Session,
    *,
    scope: ClaimScope,
    assertion_id: str,
    reason: str,
    policy_epoch: str = "manual",
) -> str:
    """Retract an ACTIVE claim (Simorgh authority). Returns the event id."""

    return _retract(
        session, scope=scope, assertion_id=assertion_id, policy_epoch=policy_epoch, reason=reason
    )


def reverse_supersession(
    session: Session, *, scope: ClaimScope, event_id: str, reason: str, policy_epoch: str = "manual"
) -> str:
    """Reverse a prior supersession/retraction by appending a REVERSES event."""

    return _reverse(
        session, scope=scope, event_id=event_id, policy_epoch=policy_epoch, reason=reason
    )


def erase_source_claims(
    session: Session,
    *,
    scope: ClaimScope,
    source_memory_id: str,
    reason: str,
    policy_epoch: str = "erasure",
) -> ErasureReport:
    """Propagate erasure of a source Memory across the claim substrate."""

    return erase_source(
        session,
        scope=scope,
        source_memory_id=source_memory_id,
        policy_epoch=policy_epoch,
        reason=reason,
    )
