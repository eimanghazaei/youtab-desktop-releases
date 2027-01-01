"""Phase 6.4.2 — internal driver helpers for :class:`LoopRunner`.

Single-session audit-emission pattern, mirroring
:mod:`app.cognitive.timeline.writer` (Phase 6.2.2) — each helper
takes a SQLAlchemy ``Session`` + a domain shape, writes one
:class:`MemoryAudit` row, and returns. The caller commits once at
the end of the iteration so per-iteration audits are atomically
visible.

These helpers are private to ``app.cognitive.loop`` — never imported
from outside the package. They exist so :class:`LoopRunner` stays
focused on driver semantics; the SQL plumbing lives here.
"""

from __future__ import annotations

from typing import Any

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_LOOP_ITERATION_COMPLETED,
    COGNITIVE_LOOP_ITERATION_CONTINUED,
    COGNITIVE_LOOP_ITERATION_ESCALATED,
    COGNITIVE_LOOP_ITERATION_STALLED,
    COGNITIVE_LOOP_ITERATION_STARTED,
    COGNITIVE_LOOP_STEP_EMITTED,
)
from app.cognitive.protocols.tenant_scope import TenantScope
from app.memory.models import MemoryAudit
from sqlalchemy.orm import Session


def emit_iteration_started(
    db: Session,
    *,
    scope: TenantScope,
    iteration_id: str,
    goal_summary: str,
    commit: bool = False,
) -> None:
    """Emit the entry-side audit row for one loop iteration.

    ``commit=True`` makes the row durable immediately instead of waiting for
    the iteration's single exit commit. The runner uses it because this row
    carries ``goal_summary`` — the only persisted record of *what the
    iteration was trying to do* — and :func:`recover_goal_summary` reads it
    back to resume. Left uncommitted, the goal is lost by exactly the
    interruption a resume exists to survive.
    """
    db.add(
        MemoryAudit(
            tenant_id=scope.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_LOOP_ITERATION_STARTED,
            target_kind="loop_iteration",
            target_id=iteration_id,
            details={
                "tenant_id": scope.tenant_id,
                "iteration_id": iteration_id,
                "goal_summary": goal_summary,
            },
        )
    )
    if commit:
        db.commit()


def recover_goal_summary(
    *,
    tenant_id: str,
    actor: str,
    iteration_id: str,
    session_factory=None,
) -> str | None:
    """The goal an iteration was pursuing, read back from its audit row.

    ``loop_checkpoint`` has no column for the goal, and adding one was
    declined at 6.4.5 on size grounds — so ``resume_from_checkpoint``
    reconstructed a sentinel and the real goal never came back. It does not
    need a column: :func:`emit_iteration_started` already persists it in
    ``memory_audit.details.goal_summary``, which is the honest record of what
    the iteration set out to do.

    Scoped by ``tenant_id`` AND ``actor`` in the query. Tenant alone is not
    isolation: the shared public tenant holds every public user, so a resume
    scoped only by tenant could read another *user's* goal by guessing an
    iteration_id. The write records ``actor = scope.user_id or "system"``; the
    read must match it, so a resume recovers only the owner's own goal (OWASP
    A01, ND-09). Operator recovery across principals is a separate authenticated
    path, not this one. Returns ``None`` when there is no such row or no
    database to ask — callers keep their sentinel rather than failing.
    """
    from app.db.database import SessionLocal

    factory = session_factory or SessionLocal
    try:
        with factory() as db:
            row = (
                db.query(MemoryAudit)
                .filter(
                    MemoryAudit.tenant_id == tenant_id,
                    MemoryAudit.actor == actor,
                    MemoryAudit.action == COGNITIVE_LOOP_ITERATION_STARTED,
                    MemoryAudit.target_id == iteration_id,
                )
                .order_by(MemoryAudit.occurred_at.asc())
                .first()
            )
    except Exception:
        return None
    if row is None or not isinstance(row.details, dict):
        return None
    goal = row.details.get("goal_summary")
    return goal if isinstance(goal, str) and goal else None


def emit_step_transition(
    db: Session,
    *,
    scope: TenantScope,
    iteration_id: str,
    step_name: str,
    status: str,
    output_summary: str | None = None,
) -> None:
    """Emit one per-step transition audit row. Called twice per step
    (RUNNING entry + final status). Phase 7.A agent dashboards drive
    step-latency + failure-rate metrics off this stream."""
    db.add(
        MemoryAudit(
            tenant_id=scope.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_LOOP_STEP_EMITTED,
            target_kind="loop_step",
            target_id=f"{iteration_id}:{step_name}",
            details={
                "tenant_id": scope.tenant_id,
                "iteration_id": iteration_id,
                "step_name": step_name,
                "status": status,
                "output_summary": output_summary,
            },
        )
    )


def emit_iteration_completed(
    db: Session,
    *,
    scope: TenantScope,
    iteration_id: str,
    step_count: int,
    wall_clock_seconds: float,
    summary: str,
) -> None:
    """Emit the exit-side audit row for a COMPLETE iteration."""
    db.add(
        MemoryAudit(
            tenant_id=scope.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_LOOP_ITERATION_COMPLETED,
            target_kind="loop_iteration",
            target_id=iteration_id,
            details={
                "tenant_id": scope.tenant_id,
                "iteration_id": iteration_id,
                "step_count": step_count,
                "wall_clock_seconds": wall_clock_seconds,
                "summary": summary,
            },
        )
    )


def emit_iteration_escalated(
    db: Session,
    *,
    scope: TenantScope,
    iteration_id: str,
    reason: str,
    checkpoint_id: str | None = None,
) -> None:
    """Emit the exit-side audit row for an ESCALATE iteration.

    Phase 6.4.4 fills in ``checkpoint_id`` once the approval-gate
    checkpoint writer lands. For 6.4.2 the field defaults to None.
    """
    db.add(
        MemoryAudit(
            tenant_id=scope.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_LOOP_ITERATION_ESCALATED,
            target_kind="loop_iteration",
            target_id=iteration_id,
            details={
                "tenant_id": scope.tenant_id,
                "iteration_id": iteration_id,
                "reason": reason,
                "checkpoint_id": checkpoint_id,
                "awaiting_approval": True,
            },
        )
    )


def emit_iteration_stalled(
    db: Session,
    *,
    scope: TenantScope,
    iteration_id: str,
    reason: str,
    exception_class: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Emit the exit-side audit row for a STALL iteration.

    ``reason`` distinguishes the stall kind:

    * ``"loop_steps_per_iteration_exceeded"``
    * ``"loop_wall_clock_exceeded"``
    * ``"step_failed"`` (any step returned status=FAILED)
    * ``"cognitive_loop_disabled"`` (flag-off short-circuit, written
      from :class:`DefaultCognitiveLoop` not here)
    """
    details: dict[str, Any] = {
        "tenant_id": scope.tenant_id,
        "iteration_id": iteration_id,
        "reason": reason,
        "exception_class": exception_class,
    }
    if extra:
        details.update(extra)
    db.add(
        MemoryAudit(
            tenant_id=scope.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_LOOP_ITERATION_STALLED,
            target_kind="loop_iteration",
            target_id=iteration_id,
            details=details,
        )
    )


def emit_iteration_continued(
    db: Session,
    *,
    scope: TenantScope,
    iteration_id: str,
    reason: str,
    checkpoint_id: str | None = None,
    verdict_id: str | None = None,
    verify_verdict: str | None = None,
    resumable: bool = False,
) -> None:
    """Emit the exit-side audit row for a CONTINUE iteration (WP-11 governed
    VERIFY→completion downgrade).

    Records the bound verdict/marker identity and the resumable checkpoint id so a
    CONTINUE is observable and traceable, without leaking any effect payload — only
    identifiers, the reason, and the (non-secret) verdict label.
    """
    db.add(
        MemoryAudit(
            tenant_id=scope.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_LOOP_ITERATION_CONTINUED,
            target_kind="loop_iteration",
            target_id=iteration_id,
            details={
                "tenant_id": scope.tenant_id,
                "iteration_id": iteration_id,
                "reason": reason,
                "checkpoint_id": checkpoint_id,
                "verdict_id": verdict_id,
                "verify_verdict": verify_verdict,
                "resumable": resumable,
            },
        )
    )


__all__ = [
    "emit_iteration_completed",
    "emit_iteration_continued",
    "emit_iteration_escalated",
    "emit_iteration_stalled",
    "emit_iteration_started",
    "emit_step_transition",
]
