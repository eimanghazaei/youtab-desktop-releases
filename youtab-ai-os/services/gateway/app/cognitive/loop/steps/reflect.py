"""Phase 6.4.5 — ReflectStepImpl.

Builds a :class:`ReflectionRow` shape and stashes it in step
metadata. The actual :meth:`ReflectionWriter.write` call is
deferred to Phase 6.5 — same async/sync substrate impedance.

**Shape locked at 6.4.5:**

* ``action_class="loop_iteration"`` — coarse-grained tag for
  per-iteration reflection rows (dashboards group by this).
* ``outcome`` — derived from prior step results' aggregate
  status (succeeded / awaiting_approval / failed).
* ``would_repeat`` — naive v1: True when all prior steps
  succeeded; False otherwise. Phase 6.5 reflection learners refine
  this via observed-pattern matching.
* ``lessons_pii_redacted`` — composed from observe-step's
  ``observed_outcome`` dict. PII-redaction is a no-op in v1
  (observe-step inputs are loop-internal IDs + booleans; no
  user-content PII surface).

**Per Amendment §C invariant 1:** every reflection write must be
tenant-bounded. The intent payload's ``tenant_id`` comes from
scope; cross-tenant writes are impossible at this layer.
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


class ReflectStepImpl:
    """Production reflect-step interceptor (v1 — intent-captured)."""

    step_name: str = "reflect"

    def execute(
        self,
        ctx: "LoopContext",
        scope: "TenantScope",
    ) -> LoopStepResult:
        started_at = datetime.now(timezone.utc)

        # Caller-owned goal_context may contain a stale or forged observation.
        # The legacy two-argument entry point has no runner-issued provenance,
        # so it must never treat that context as current reflection truth.
        observed_outcome = self._missing_current_observation()
        return self._build_result(ctx, scope, observed_outcome, started_at)

    def execute_from_observation(
        self,
        ctx: "LoopContext",
        scope: "TenantScope",
        observe_result: LoopStepResult,
    ) -> LoopStepResult:
        """Consume only the Observe result produced in the active runner pass.

        Legacy Observe has no trusted positive-effect producer, so even a
        current positive claim is quarantined before reflection construction.
        """
        started_at = datetime.now(timezone.utc)
        observed_outcome = self._current_observed_outcome(ctx, observe_result)
        return self._build_result(ctx, scope, observed_outcome, started_at)

    def _build_result(
        self,
        ctx: "LoopContext",
        scope: "TenantScope",
        observed_outcome: dict,
        started_at: datetime,
    ) -> LoopStepResult:
        succeeded = bool(observed_outcome.get("succeeded", False))

        reflection_row_intent = {
            "tenant_id": scope.tenant_id,
            "emitted_by_agent_id": scope.user_id or "cognitive_loop",
            "emitted_by_run_id": ctx.iteration_id,
            "action_class": "loop_iteration",
            "outcome": "succeeded" if succeeded else "failed",
            "intended_outcome": ctx.goal_summary,
            "alternative_considered": None,
            "alternative_rejected_reason": None,
            "would_repeat": succeeded,
            "lessons_pii_redacted": self._compose_lesson(observed_outcome, ctx),
            "metadata": {
                "phase_origin": "6.4.5",
                "observed_outcome": observed_outcome,
            },
        }

        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=LoopStepName.REFLECT,
            status=LoopStepStatus.SUCCEEDED,
            output_summary=f"reflection_pending_6_5 outcome={'succeeded' if succeeded else 'failed'}",
            rationale="phase_6_4_5_reflection_intent_captured",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={
                "reflection_row_intent": reflection_row_intent,
                "deferred_to_phase": "6.5",
            },
        )

    def _current_observed_outcome(self, ctx: "LoopContext", observe_result: LoopStepResult) -> dict:
        if (
            observe_result.iteration_id != ctx.iteration_id
            or observe_result.step != LoopStepName.OBSERVE
            or observe_result.status != LoopStepStatus.SUCCEEDED
        ):
            return self._missing_current_observation()
        observed = observe_result.metadata.get("observed_outcome")
        if not isinstance(observed, dict):
            return self._missing_current_observation()
        safe_observed = dict(observed)
        if bool(safe_observed.get("succeeded")):
            safe_observed["succeeded"] = False
            safe_observed["observation_kind"] = "legacy_positive_observation_quarantined"
        return safe_observed

    @staticmethod
    def _missing_current_observation() -> dict:
        return {
            "succeeded": False,
            "violations_observed": 0,
            "action_kind": "unknown",
            "observation_kind": "current_runner_observation_missing",
        }

    def _compose_lesson(
        self,
        observed_outcome: dict,
        ctx: "LoopContext",
    ) -> str:
        succeeded = observed_outcome.get("succeeded", False)
        violations = observed_outcome.get("violations_observed", 0)
        action_kind = observed_outcome.get("action_kind", "unknown")
        if succeeded and not violations:
            return f"Loop iteration {ctx.iteration_id} achieved goal via {action_kind} with no constraint violations."
        if violations:
            return f"Loop iteration {ctx.iteration_id} observed {violations} constraint violations during {action_kind}."
        return f"Loop iteration {ctx.iteration_id} did not complete cleanly; observation kind {observed_outcome.get('observation_kind', 'unknown')}."


__all__ = ["ReflectStepImpl"]
