"""Phase 6.4.5 — RetrieveStepImpl.

Records the reflection-context recall INTENT in step metadata.
The actual async :meth:`MemoryBus.recall_by_category` call is
deferred to Phase 6.5 (when the protocol substrate resolves the
async/sync impedance).

**Why deferred:** :class:`LoopStepInterceptor.execute` is sync
(Phase 6.0.8 protocol contract); :class:`MemoryBus` methods are
async. Bridging via ``asyncio.run()`` introduces nested-event-loop
risk in production agents that may already be inside a running
loop. Phase 6.5 will either (a) introduce a sync `recall_*` family
on the bus, (b) make step interceptors async, or (c) inject an
async-bridge executor at the LoopRunner level.

For 6.4.5, the intent is captured as a structured query in
``metadata.recall_intent`` so Phase 6.5 can pick it up
transparently. Dashboards see this as "recall_pending_6_5".

**Limits honoured at intent level:**
:data:`~app.cognitive.loop.limits.MAX_REFLECTION_CONTEXT_COUNT` +
:data:`~app.cognitive.loop.limits.MAX_REFLECTION_CONTEXT_HORIZON_DAYS`
thread into the intent payload.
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


class RetrieveStepImpl:
    """Production retrieve-step interceptor (v1 — intent-captured)."""

    step_name: str = "retrieve"

    def execute(
        self,
        ctx: "LoopContext",
        scope: "TenantScope",
    ) -> LoopStepResult:
        from app.cognitive.loop.limits import (
            MAX_REFLECTION_CONTEXT_COUNT,
            MAX_REFLECTION_CONTEXT_HORIZON_DAYS,
        )

        started_at = datetime.now(timezone.utc)

        recall_intent = {
            "tenant_id": scope.tenant_id,
            "category": "reflective_memory",
            "limit": MAX_REFLECTION_CONTEXT_COUNT,
            "horizon_days": MAX_REFLECTION_CONTEXT_HORIZON_DAYS,
            "phase_6_5_will_execute": True,
        }

        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.RETRIEVE,
            status=LoopStepStatus.SUCCEEDED,
            output_summary="recall_pending_6_5",
            rationale="phase_6_4_5_recall_intent_captured",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={
                "recall_intent": recall_intent,
                "recall_hits_count": 0,
                "deferred_to_phase": "6.5",
            },
        )


__all__ = ["RetrieveStepImpl"]
