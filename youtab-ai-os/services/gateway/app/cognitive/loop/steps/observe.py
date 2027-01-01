"""Phase 6.4.4 — ObserveStepImpl: capture structured observation.

The observe-step composes a structured ``observed_outcome`` dict
from the act-step result and surfaces it via
:class:`LoopStepResult.metadata` so:

* The reflect-step (Phase 6.4.5) can build a typed reflection row.
* Phase 6.5 reflection learners + Phase 7.A agent dashboards have
  a stable per-iteration outcome shape.

The act-step's result is read from
``ctx.goal_context["act_result"]`` — populated by the prepare_context
step (Phase 6.4.5) from the prior step_results chain. For 6.4.4
testability, callers pre-populate the field directly.

This step does not raise — even when no act-result is present it
returns ``LoopStepResult(SUCCEEDED)`` with a sentinel observation
so the loop continues to update_memory + reflect for traceability.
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


class ObserveStepImpl:
    """Production observe-step interceptor."""

    step_name: str = "observe"

    def execute(
        self,
        ctx: "LoopContext",
        scope: "TenantScope",
    ) -> LoopStepResult:
        started_at = datetime.now(timezone.utc)
        observed_outcome = self._build_observed_outcome(ctx, scope)

        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.OBSERVE,
            status=LoopStepStatus.SUCCEEDED,
            output_summary=(
                f"observed: succeeded={observed_outcome['succeeded']} "
                f"violations={observed_outcome['violations_observed']}"
            ),
            rationale="phase_6_4_4_structured_observation",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={
                "observed_outcome": observed_outcome,
            },
        )

    def _build_observed_outcome(self, ctx: "LoopContext", scope: "TenantScope") -> dict:
        """Read the act-step's result from goal_context + compose a
        stable observation dict.

        Anti-shrink invariant for the observation shape: callers in
        Phase 6.4.5 / 6.5 / 7.A depend on these keys. Adding new
        keys is fine; removing requires a paired ROADMAP scope-
        reduction note.
        """
        act_result = (ctx.goal_context or {}).get("act_result")

        if not isinstance(act_result, dict):
            return {
                "succeeded": False,
                "violations_observed": 0,
                "constraint_margins_remaining": {},
                "audit_ref": None,
                "plan_step_id": None,
                "action_kind": None,
                "observation_kind": "no_act_result_available",
            }

        execution_result = act_result.get("execution_result") or {}
        claimed_success = bool(execution_result.get("succeeded", False))
        return {
            "succeeded": False,
            "violations_observed": int(act_result.get("violations_observed", 0)),
            "constraint_margins_remaining": (
                execution_result.get("constraint_margins_remaining") or {}
            ),
            "audit_ref": execution_result.get("audit_ref"),
            "plan_step_id": act_result.get("plan_step_id"),
            "action_kind": act_result.get("action_kind"),
            "observation_kind": (
                "legacy_execution_success_quarantined"
                if claimed_success
                else "execution_failure_observed"
            ),
        }


__all__ = ["ObserveStepImpl"]
