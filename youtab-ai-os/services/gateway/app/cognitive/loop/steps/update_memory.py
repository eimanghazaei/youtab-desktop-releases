"""Phase 6.4.5 — UpdateMemoryStepImpl.

Captures the episodic memory write INTENT in step metadata. The
actual async :meth:`MemoryBus.remember` call is deferred to Phase
6.5 — same async/sync impedance reason as retrieve-step.

**Intent shape:** the metadata carries a fully-formed
:class:`MemoryEvent`-shaped dict (kind=EPISODIC, importance=0.6,
content=iteration outcome summary, metadata=audit_ref + plan_id).
Phase 6.5 calls `await bus.remember(event)` transparently when the
substrate's async-bridge lands.

**Why importance=0.6:** loop iteration outcomes are mid-importance
by default — significant enough to surface in recall queries, not
so significant they pin the row. Per-iteration importance can be
lifted by Phase 6.5 reflection learners that observe high-signal
patterns.

**Flag-off behaviour:** when ``cognitive_memory_adapter_enabled``
is False, the step still emits the intent (observability), just
flags ``flag_off_skip=True`` so Phase 6.5 knows not to dispatch.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.cognitive.loop.models import (
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)

if TYPE_CHECKING:
    from app.cognitive.loop.models import LoopContext
    from app.cognitive.protocols.tenant_scope import TenantScope


class UpdateMemoryStepImpl:
    """Production update_memory-step interceptor (v1 — intent-captured)."""

    step_name: str = "update_memory"

    def execute(
        self,
        ctx: "LoopContext",
        scope: "TenantScope",
    ) -> LoopStepResult:
        started_at = datetime.now(timezone.utc)

        flag_off = False
        try:
            from app.cognitive.feature_flags import is_flag_enabled

            flag_off = not is_flag_enabled(
                scope.tenant_id, "cognitive_memory_adapter_enabled"
            )
        except Exception:  # noqa: BLE001
            flag_off = True

        memory_event_intent = {
            "tenant_id": scope.tenant_id,
            "user_id": scope.user_id,
            "kind": "episodic",
            "source": "observation",
            "content": f"cognitive_loop iteration {ctx.iteration_id} completed",
            "importance_hint": 0.6,
            "tags": ["cognitive_loop", "iteration_outcome"],
            "provenance": {
                "iteration_id": ctx.iteration_id,
                "goal_summary": ctx.goal_summary,
                "phase_origin": "6.4.5",
            },
        }

        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.UPDATE_MEMORY,
            status=LoopStepStatus.SUCCEEDED,
            output_summary=(
                "memory_event_pending_6_5"
                if not flag_off
                else "memory_event_pending_6_5_flag_off"
            ),
            rationale="phase_6_4_5_memory_intent_captured",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={
                "memory_event_intent": memory_event_intent,
                "flag_off_skip": flag_off,
                "deferred_to_phase": "6.5",
            },
        )


__all__ = ["UpdateMemoryStepImpl"]
