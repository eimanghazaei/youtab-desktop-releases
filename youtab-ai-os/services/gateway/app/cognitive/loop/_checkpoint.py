"""Phase 6.4.4 — loop_checkpoint writer helper.

Single-session pattern mirroring :mod:`app.cognitive.loop._driver`
(Phase 6.4.2) and :mod:`app.cognitive.timeline.writer` (Phase 6.2.2).

The helper writes one :class:`LoopCheckpointRow` row when the
act-step decides the iteration needs human review. The matching
audit row (``cognitive_loop_iteration_escalated``) is emitted by
the :class:`LoopRunner` driver via :func:`emit_iteration_escalated`
at iteration exit, so this module focuses on the checkpoint table
write only.

Phase 6.7 approval workflow polls ``loop_checkpoint WHERE
awaiting_approval=TRUE`` to surface pending approvals. On approval
decision, Phase 6.7 calls :meth:`CognitiveLoop.resume_from_checkpoint`
(wired Phase 6.4.5) which reads the checkpoint and resumes
execution from the captured step.
"""

from __future__ import annotations

import uuid
import hashlib
import json
import logging
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.cognitive.loop.models import LoopStepName
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_loop_models import LoopCheckpointRow
from app.cognitive.constraint_aware_execution.models import ConstraintEnvelope, ExecutableAction

log = logging.getLogger(__name__)


# A digest without a domain marker can be replayed as though it belonged to a
# different hashing protocol that happened to serialize the same JSON.  The
# marker changes only newly-created checkpoints; historical 64-hex bindings
# remain readable and approvable because their stored digest is evidence, not
# something the legacy decider reconstructs from unavailable historical input.
_APPROVAL_EFFECT_DIGEST_DOMAIN = b"youtab:legacy-cognitive-approval-effect:v2\x00"


def approval_effect_digest(
    *, action: ExecutableAction, envelope: ConstraintEnvelope, scope: TenantScope
) -> str:
    """Canonical binding for exactly the actor, action and policy reviewed."""
    payload = {
        "action": action.model_dump(mode="json"),
        "envelope": envelope.model_dump(mode="json"),
        "tenant_id": scope.tenant_id,
        "user_id": scope.user_id,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(_APPROVAL_EFFECT_DIGEST_DOMAIN + canonical.encode("utf-8")).hexdigest()


def write_approval_checkpoint(
    db: Session,
    *,
    scope: TenantScope,
    iteration_id: str,
    current_step: LoopStepName,
    completed_steps: tuple[LoopStepName, ...],
    approval_timeout_hours: int | None = None,
    action: ExecutableAction,
    envelope: ConstraintEnvelope,
) -> str:
    """Persist one loop_checkpoint row when an iteration enters the
    approval-gate.

    Returns the ``checkpoint_id`` (caller threads it into the
    iteration_escalated audit row + LoopStepResult.metadata so the
    approval workflow can correlate audit -> checkpoint -> resume).

    Tenancy invariant (OWASP A01): the row's ``tenant_id`` comes
    from ``scope.tenant_id`` — the caller is responsible for
    asserting scope matches the iteration's tenant BEFORE calling
    this helper. The :class:`ActStepImpl` does this via
    ``ctx.tenant_id == scope.tenant_id`` cross-check upstream.

    **Phase 6.7 Commit 6.7.2 — approval_timeout_hours wire-through.**
    The optional ``approval_timeout_hours`` is populated from
    ``ConstraintEnvelope.approval_timeout_hours`` by the act-step at
    the call site. Persisted so ``ApprovalQueueReaderImpl`` can
    compute the on-read expiry formula
    ``captured_at + approval_timeout_hours < now`` (design §3 + §10
    item 5). ``None`` = no timeout (existing indefinite-pending
    behaviour). Bounds [1, 720] are enforced by the Pydantic
    ConstraintEnvelope.approval_timeout_hours field; the DB column
    accepts any positive int.
    """
    checkpoint_id = f"cp-{iteration_id}-{uuid.uuid4().hex[:8]}"
    db.add(
        LoopCheckpointRow(
            checkpoint_id=checkpoint_id,
            tenant_id=scope.tenant_id,
            iteration_id=iteration_id,
            current_step=current_step.value,
            completed_steps=[s.value for s in completed_steps],
            awaiting_approval=True,
            captured_at=datetime.now(timezone.utc),
            approval_timeout_hours=approval_timeout_hours,
            effect_digest=approval_effect_digest(action=action, envelope=envelope, scope=scope),
            policy_epoch=envelope.policy_epoch,
            actor_user_id=scope.user_id,
        )
    )
    return checkpoint_id


INTERRUPT_CHECKPOINT_KINDS: tuple[str, ...] = (
    "loop_wall_clock_exceeded",
    "loop_steps_per_iteration_exceeded",
    "step_interceptor_missing",
    "step_failed",
)
"""The four ways :meth:`LoopRunner.iterate` stops short of COMPLETE without
a human being asked anything. Each one used to end the iteration with an
audit row and nothing else — the work done by the steps that had already
succeeded was gone. Each now writes an interrupt checkpoint first."""


def write_interrupt_checkpoint(
    *,
    scope: TenantScope,
    iteration_id: str,
    current_step: LoopStepName,
    completed_steps: tuple[LoopStepName, ...],
    reason: str,
    session_factory=None,
) -> str | None:
    """Persist a resume point for an iteration that is about to stop short.

    Returns the ``checkpoint_id``, or ``None`` if the row could not be
    written — a checkpoint that cannot be saved must not turn a stalled
    iteration into a crashed one, so the caller gets ``None`` and carries on.

    Two things make this different from :func:`write_approval_checkpoint`,
    and both are the point of it:

    **It commits, in its own session.** ``LoopRunner.iterate`` opens one
    session and commits once, at the very end. Anything added to that session
    is uncommitted until the iteration returns — so a checkpoint written into
    it would be lost by exactly the interruption it exists to survive. This
    helper opens its own session and commits before returning, so the resume
    point is on disk the instant the runner decides to stop.

    **``awaiting_approval`` is False.** Nobody is being asked for a decision;
    the iteration ran out of the wall-clock or step-count it was given, or a
    step failed. The approval queue reads ``awaiting_approval = TRUE`` and
    must not surface these — an operator has nothing to approve. Resumption
    reads the row by ``(tenant_id, iteration_id)``, which
    ``ix_loop_checkpoint_tenant_iteration`` already covers.

    This is not a limit being softened. ``MAX_LOOP_ITERATION_WALL_CLOCK_SECONDS``
    still stops the iteration where it always did; what changes is that
    stopping now leaves something behind to continue from.

    ``effect_digest``/``policy_epoch``/``actor_user_id`` are left unset: those
    bind an *approval* to the exact effect reviewed (ADR-0050), and an
    interrupt checkpoint is not an approval — nothing here is being cleared
    for a sensitive action.
    """
    from app.db.database import SessionLocal

    factory = session_factory or SessionLocal
    checkpoint_id = f"cp-{iteration_id}-{uuid.uuid4().hex[:8]}"
    try:
        with factory() as db:
            db.add(
                LoopCheckpointRow(
                    checkpoint_id=checkpoint_id,
                    tenant_id=scope.tenant_id,
                    iteration_id=iteration_id,
                    current_step=current_step.value,
                    completed_steps=[s.value for s in completed_steps],
                    awaiting_approval=False,
                    captured_at=datetime.now(timezone.utc),
                    approval_timeout_hours=None,
                )
            )
            db.commit()
    except Exception as exc:  # noqa: BLE001 — see docstring
        log.warning(
            "interrupt checkpoint not written for iteration %s (%s: %s); " "reason was %s",
            iteration_id,
            type(exc).__name__,
            exc,
            reason,
        )
        return None
    return checkpoint_id


def load_latest_checkpoint(
    *,
    tenant_id: str,
    iteration_id: str,
    session_factory=None,
) -> LoopCheckpointRow | None:
    """The newest checkpoint for an iteration, or ``None``.

    Scoped by ``tenant_id`` in the query itself, not filtered after the fact:
    a resume must not be able to read another tenant's checkpoint even by
    guessing an iteration_id (OWASP A01).
    """
    from app.db.database import SessionLocal

    factory = session_factory or SessionLocal
    try:
        with factory() as db:
            return (
                db.query(LoopCheckpointRow)
                .filter(
                    LoopCheckpointRow.tenant_id == tenant_id,
                    LoopCheckpointRow.iteration_id == iteration_id,
                )
                .order_by(LoopCheckpointRow.captured_at.desc())
                .first()
            )
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "checkpoint lookup failed for iteration %s (%s: %s)",
            iteration_id,
            type(exc).__name__,
            exc,
        )
        return None


__all__ = [
    "INTERRUPT_CHECKPOINT_KINDS",
    "approval_effect_digest",
    "load_latest_checkpoint",
    "write_approval_checkpoint",
    "write_interrupt_checkpoint",
]
