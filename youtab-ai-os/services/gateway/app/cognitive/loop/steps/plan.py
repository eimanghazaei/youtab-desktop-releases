"""Phase 6.4.3 — PlanStep production wiring (v1: single-step plan).

Per the operator-locked Phase 6.4.3 scope (Q3 default), the plan
step always emits a single-step :class:`Plan` whose lone
:class:`PlanStep` description equals the iteration goal summary.
This makes the plan substrate threadable end-to-end through the
loop without depending on the deliberative-planning logic that
Phase 6.5 / 6.6 / future revisions will fill in.

The plan is NOT persisted in 6.4.3 — the :class:`PlanRepresentation`
production wiring is its own future-phase work. Instead, the plan
is stashed in :class:`LoopStepResult.metadata["plan"]` (as a dict)
so the act-step (Phase 6.4.4) can consume it via the same
in-memory ``LoopStepResult`` chain.

**Failure modes:** the v1 plan generation is deterministic and
cannot fail except via programmer error (e.g. ``goal_summary``
violating shape constraints — already enforced upstream by
:class:`LoopContext`). Any unhandled exception is caught by the
:class:`LoopRunner` driver and converted to FAILED.

**Timeline event (Q2 default):** when both flags are on, one
``timeline_event`` row with ``kind="agent_action"`` is written;
parent_event_id chains back to the iteration-level event.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.cognitive.loop.models import (
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)
from app.cognitive.planning.models import (
    Plan,
    PlanStatus,
    PlanStep,
    PlanStepStatus,
    StepReversibility,
)

if TYPE_CHECKING:
    from app.cognitive.loop.models import LoopContext
    from app.cognitive.protocols.tenant_scope import TenantScope


class PlanStepImpl:
    """Production plan-step interceptor (v1 — single-step plan).

    Phase 6.5+ replaces this with a deliberative planner that
    consumes the reason-step's intermediate thought + reflection
    context to produce a multi-step DAG. The v1 single-step shape
    is the minimum viable plan substrate that the act-step can
    consume.
    """

    step_name: str = "plan"

    def execute(
        self,
        ctx: "LoopContext",
        scope: "TenantScope",
    ) -> LoopStepResult:
        started_at = datetime.now(timezone.utc)

        plan = self._build_single_step_plan(ctx=ctx, scope=scope)

        self._maybe_emit_timeline_event(
            scope=scope,
            ctx=ctx,
            plan_id=plan.plan_id,
        )

        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.PLAN,
            status=LoopStepStatus.SUCCEEDED,
            output_summary="single-step path",
            rationale="phase_6_4_3_v1_single_step_plan",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={
                "plan_id": plan.plan_id,
                "plan_step_count": len(plan.steps),
                "plan": plan.model_dump(mode="json"),
            },
        )

    def _build_single_step_plan(
        self,
        *,
        ctx: "LoopContext",
        scope: "TenantScope",
    ) -> Plan:
        plan_id = f"plan-{ctx.iteration_id}-{uuid.uuid4().hex[:8]}"
        step_id = f"{plan_id}:step-1"
        return Plan(
            plan_id=plan_id,
            tenant_id=scope.tenant_id,
            goal_summary=ctx.goal_summary,
            steps=(
                PlanStep(
                    step_id=step_id,
                    description=ctx.goal_summary,
                    action_kind="cognitive_loop_act",
                    reversibility=StepReversibility.REVERSIBLE,
                    status=PlanStepStatus.READY,
                    metadata={
                        "iteration_id": ctx.iteration_id,
                        "phase_origin": "6.4.3",
                    },
                ),
            ),
            dependencies=(),
            status=PlanStatus.SUBMITTED,
            constraint_envelope=ctx.constraint_envelope,
        )

    def _maybe_emit_timeline_event(
        self,
        *,
        scope: "TenantScope",
        ctx: "LoopContext",
        plan_id: str,
    ) -> None:
        try:
            from app.cognitive.feature_flags import is_flag_enabled
            from app.cognitive.timeline.models import (
                TimelineEvent,
                TimelineEventKind,
            )
            from app.cognitive.timeline.protocols import DefaultTimelineWriter
        except ImportError:
            return

        if not is_flag_enabled(scope.tenant_id, "cognitive_loop_enabled"):
            return
        if not is_flag_enabled(scope.tenant_id, "cognitive_timeline_enabled"):
            return

        event = TimelineEvent(
            event_id=f"{ctx.iteration_id}:plan",
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            kind=TimelineEventKind.AGENT_ACTION,
            occurred_at=datetime.now(timezone.utc),
            payload={
                "step": "plan",
                "plan_id": plan_id,
                "plan_kind": "single_step_v1",
            },
            actor=scope.user_id or "cognitive_loop",
            parent_event_id=f"{ctx.iteration_id}:iteration",
        )
        try:
            DefaultTimelineWriter().append(event, scope=scope)
        except Exception:  # noqa: BLE001
            pass


__all__ = ["PlanStepImpl"]
