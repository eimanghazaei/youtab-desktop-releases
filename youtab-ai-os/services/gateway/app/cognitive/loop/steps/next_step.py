"""Phase 6.4.5 — NextStepStepImpl.

Pure decision logic — no bus calls, no async. The simplest
fully-wired step in 6.4.5.

**v1 decision matrix** (operator-locked Q5 default 2026-05-16):

* If any prior step result has ``status=FAILED`` → ``STALL``.
* If any prior step result has ``status=AWAITING_APPROVAL`` →
  ``ESCALATE``.
* Otherwise → ``COMPLETE``.
* Never returns ``CONTINUE`` in v1 (multi-iteration loops land
  Phase 6.5+; single-iteration is sufficient for the LoopRunner
  driver's current scope).

**How prior step results reach next_step:** the LoopRunner driver
threads ``step_results`` through ``ctx.goal_context['step_results']``
when invoking each step (Phase 6.4.2 driver did not yet — Phase
6.5 may refine this threading). For 6.4.5 testability, callers
pre-populate ``ctx.goal_context['step_results']`` directly; in
production the driver populates it.

**Anti-shrink invariant** (`COGNITIVE_DOCTRINE.md` §16): the 4
decision values
(:class:`~app.cognitive.loop.models.LoopIterationDecision`) cannot
shrink. v1 emits only 3 of the 4; Phase 6.5+ activates CONTINUE.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.cognitive.loop.models import (
    LoopIterationDecision,
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)

if TYPE_CHECKING:
    from app.cognitive.loop.models import LoopContext
    from app.cognitive.protocols.tenant_scope import TenantScope


class NextStepStepImpl:
    """Production next_step-step interceptor."""

    step_name: str = "next_step"

    def execute(
        self,
        ctx: "LoopContext",
        scope: "TenantScope",
    ) -> LoopStepResult:
        started_at = datetime.now(timezone.utc)
        decision = self._decide(ctx)
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.NEXT_STEP,
            status=LoopStepStatus.SUCCEEDED,
            output_summary=f"decision={decision.value}",
            rationale="phase_6_4_5_decision_aggregator_v1",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={
                "decision": decision.value,
                "decision_aggregator": "v1_static_no_continue",
            },
        )

    def _decide(self, ctx: "LoopContext") -> LoopIterationDecision:
        prior_results = (ctx.goal_context or {}).get("step_results") or []
        for result in prior_results:
            if isinstance(result, dict):
                status = result.get("status")
            else:
                status = getattr(result, "status", None)
                if status is not None and hasattr(status, "value"):
                    status = status.value
            if status == LoopStepStatus.FAILED.value or status == "failed":
                return LoopIterationDecision.STALL
            if status == LoopStepStatus.AWAITING_APPROVAL.value or status == "awaiting_approval":
                return LoopIterationDecision.ESCALATE
        return LoopIterationDecision.COMPLETE


__all__ = ["NextStepStepImpl"]
