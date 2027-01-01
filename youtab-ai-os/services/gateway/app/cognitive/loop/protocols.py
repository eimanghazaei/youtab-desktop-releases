"""Cognitive-loop protocols — the 9-step contract.

Per :doc:`COGNITION_DIRECTION` §6 #6 (sequence implication):

> Phase 6.4 (Cognitive Loop substrate): codifies the 9-step loop with
> explicit reflect-step writing typed reflection rows + explicit
> context-retrieval step consulting them.

Phase 6.0.8 ships protocols; Phase 6.4 wires the production
implementation that composes the 9 sub-step protocols into one
:class:`CognitiveLoop.iterate` call.
"""

from __future__ import annotations

from typing import Protocol

from app.cognitive.loop.models import (
    LoopCheckpoint,
    LoopContext,
    LoopIterationResult,
    LoopStepResult,
)
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope

# ===========================================================================
# Per-step interceptor protocols.
# ===========================================================================


class LoopStepInterceptor(Protocol):
    """One step in the 9-step loop. Production implementations
    compose these into the full :class:`CognitiveLoop`."""

    step_name: str

    def execute(self, ctx: LoopContext, scope: TenantScope) -> LoopStepResult: ...


class PrepareContextStep(LoopStepInterceptor, Protocol): ...


class RetrieveStep(LoopStepInterceptor, Protocol): ...


class ReasonStep(LoopStepInterceptor, Protocol): ...


class PlanStep(LoopStepInterceptor, Protocol): ...


class ActStep(LoopStepInterceptor, Protocol): ...


class ObserveStep(LoopStepInterceptor, Protocol): ...


class VerifyStep(LoopStepInterceptor, Protocol): ...


class UpdateMemoryStep(LoopStepInterceptor, Protocol): ...


class ReflectStep(LoopStepInterceptor, Protocol): ...


class NextStepStep(LoopStepInterceptor, Protocol): ...


# ===========================================================================
# Top-level loop contract.
# ===========================================================================


class CognitiveLoop(Protocol):
    """Top-level loop driver. Composes the 9 step interceptors into a
    single iteration.

    Phase 6.4 wires the production implementation that:

    1. Calls each step interceptor in order.
    2. Emits :class:`Observable` events for each step transition.
    3. Captures checkpoints at approval-gate transitions.
    4. Surfaces failures via :class:`LoopStepFailed` with structured
       step_name + reason.
    """

    def iterate(self, ctx: LoopContext, scope: TenantScope) -> LoopIterationResult: ...

    def resume_from_checkpoint(
        self, checkpoint: LoopCheckpoint, scope: TenantScope
    ) -> LoopIterationResult: ...


# ===========================================================================
# Defaults — skeleton-only, every method raises NotImplementedYet(6.4).
# ===========================================================================


_PHASE = "6.4"


class DefaultCognitiveLoop:
    """Default :class:`CognitiveLoop` implementation.

    Phase 6.4.1 wires the dormant-by-flag short-circuit:

    * When ``cognitive_loop_enabled`` is False for the tenant
      (default — flag defaults to False), :meth:`iterate` returns
      ``LoopIterationResult(decision=STALL, summary="cognitive_loop_disabled")``
      WITHOUT raising. This honours the rollout discipline
      operator-locked at Phase 6.0.1.
    * When the flag is True, :meth:`iterate` defers to
      :class:`LoopRunner` (Phase 6.4.2+). Until 6.4.2 wires the
      runner, the flag-ON path raises
      :class:`NotImplementedYet(phase="6.4.2")`.
    """

    def iterate(self, ctx, scope):
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_loop_enabled"):
            from app.cognitive.loop.models import (
                LoopIterationDecision,
                LoopIterationResult,
            )

            return LoopIterationResult(
                iteration_id=getattr(ctx, "iteration_id", "disabled"),
                decision=LoopIterationDecision.STALL,
                summary="cognitive_loop_disabled",
            )
        # Flag-ON path: construct the runner WITH the production step interceptors
        # so the enabled loop actually reaches PREPARE → … → ACT → VERIFY →
        # COMPLETE/CONTINUE, rather than stalling at an unwired first step. All ten
        # step impls are executable (none raise NotImplementedYet). VERIFY derives
        # its authority from the trusted ACT the runner admits.
        #
        # Fail-closed reachability (WP-11): the production ACT step produces an
        # UNTRUSTED executor claim — a trusted WP-11 effect additionally requires a
        # registered effect adapter + dispatcher (the effects / tool-executor domain,
        # tracked separately; NOT wired here). Until that lands, ACT is quarantined
        # and the iteration fail-closes (STALL) without ever reaching COMPLETE. When
        # a trusted ACT IS present, VERIFY governs completion and the gate withholds
        # COMPLETE (CONTINUE) unless a durable PASS backs the effect. This never
        # completes on unverified state.
        from app.cognitive.loop.runner import LoopRunner

        runner = LoopRunner(
            prepare_context=DefaultPrepareContextStep(),
            retrieve=DefaultRetrieveStep(),
            reason=DefaultReasonStep(),
            plan=DefaultPlanStep(),
            act=DefaultActStep(),
            observe=DefaultObserveStep(),
            verify=DefaultVerifyStep(),
            update_memory=DefaultUpdateMemoryStep(),
            reflect=DefaultReflectStep(),
            next_step=DefaultNextStepStep(),
        )
        return runner.iterate(ctx, scope)

    def resume_from_checkpoint(self, checkpoint, scope):
        from app.cognitive.feature_flags import is_flag_enabled

        if not is_flag_enabled(scope.tenant_id, "cognitive_loop_enabled"):
            from app.cognitive.loop.models import (
                LoopIterationDecision,
                LoopIterationResult,
            )

            return LoopIterationResult(
                iteration_id=checkpoint.iteration_id,
                decision=LoopIterationDecision.STALL,
                summary="cognitive_loop_disabled",
            )
        raise NotImplementedYet("CognitiveLoop.resume_from_checkpoint", phase="6.4.5")


class _BaseSkeletonStep:
    """Shared skeleton for the 9 step interceptors."""

    step_name: str = ""

    def execute(self, ctx, scope):
        raise NotImplementedYet(
            f"LoopStepInterceptor[{self.step_name}].execute",
            phase=_PHASE,
        )


class DefaultPrepareContextStep:
    """Phase 6.4.5 — production prepare_context-step.

    Delegates to :class:`app.cognitive.loop.steps.PrepareContextStepImpl`.
    """

    step_name: str = "prepare_context"

    def execute(self, ctx, scope):
        from app.cognitive.loop.steps.prepare_context import PrepareContextStepImpl

        return PrepareContextStepImpl().execute(ctx, scope)


class DefaultRetrieveStep:
    """Phase 6.4.5 — production retrieve-step.

    Delegates to :class:`app.cognitive.loop.steps.RetrieveStepImpl`.
    """

    step_name: str = "retrieve"

    def execute(self, ctx, scope):
        from app.cognitive.loop.steps.retrieve import RetrieveStepImpl

        return RetrieveStepImpl().execute(ctx, scope)


class DefaultReasonStep:
    """Phase 6.4.3 — production reason-step.

    Delegates to :class:`app.cognitive.loop.steps.ReasonStepImpl`.
    Importing lazily inside ``execute`` keeps the module-import
    graph identical to Phase 6.0.8 (no eager dependency on
    ``model_router`` / ``timeline`` at protocols import time).
    """

    step_name: str = "reason"

    def execute(self, ctx, scope):
        from app.cognitive.loop.steps.reason import ReasonStepImpl

        return ReasonStepImpl().execute(ctx, scope)


class DefaultPlanStep:
    """Phase 6.4.3 — production plan-step (v1 single-step plan).

    Delegates to :class:`app.cognitive.loop.steps.PlanStepImpl`.
    """

    step_name: str = "plan"

    def execute(self, ctx, scope):
        from app.cognitive.loop.steps.plan import PlanStepImpl

        return PlanStepImpl().execute(ctx, scope)


class DefaultActStep:
    """Phase 6.4.4 — production act-step.

    Delegates to :class:`app.cognitive.loop.steps.ActStepImpl`.
    Lazy import inside ``execute`` preserves the Phase 6.0.8
    module-import graph (no eager constraint_aware_execution / DB
    dependency at protocols import time).
    """

    step_name: str = "act"

    def execute(self, ctx, scope):
        from app.cognitive.loop.steps.act import ActStepImpl

        return ActStepImpl().execute(ctx, scope)


class DefaultObserveStep:
    """Phase 6.4.4 — production observe-step.

    Delegates to :class:`app.cognitive.loop.steps.ObserveStepImpl`.
    """

    step_name: str = "observe"

    def execute(self, ctx, scope):
        from app.cognitive.loop.steps.observe import ObserveStepImpl

        return ObserveStepImpl().execute(ctx, scope)


class DefaultVerifyStep:
    """Phase 6.4.6 — production VERIFY-step. Delegates to VerifyStepImpl.

    The runner drives VERIFY via :meth:`execute_from_act_evidence`, passing the ACT
    step result so verification authority is derived from trusted ACT evidence, not
    caller input. :meth:`execute` remains a fail-closed fallback."""

    step_name: str = "verify"

    def execute(self, ctx, scope):
        from app.cognitive.loop.steps.verify import VerifyStepImpl

        return VerifyStepImpl().execute(ctx, scope)

    def execute_from_act_evidence(self, ctx, scope, act_result):
        from app.cognitive.loop.steps.verify import VerifyStepImpl

        return VerifyStepImpl().execute_from_act_evidence(ctx, scope, act_result)


class DefaultUpdateMemoryStep:
    """Phase 6.4.5 — production update_memory-step.

    Delegates to :class:`app.cognitive.loop.steps.UpdateMemoryStepImpl`.
    """

    step_name: str = "update_memory"

    def execute(self, ctx, scope):
        from app.cognitive.loop.steps.update_memory import UpdateMemoryStepImpl

        return UpdateMemoryStepImpl().execute(ctx, scope)


class DefaultReflectStep:
    """Phase 6.4.5 — production reflect-step.

    Delegates to :class:`app.cognitive.loop.steps.ReflectStepImpl`.
    """

    step_name: str = "reflect"

    def execute(self, ctx, scope):
        from app.cognitive.loop.steps.reflect import ReflectStepImpl

        return ReflectStepImpl().execute(ctx, scope)

    def execute_from_observation(self, ctx, scope, observe_result):
        from app.cognitive.loop.steps.reflect import ReflectStepImpl

        return ReflectStepImpl().execute_from_observation(ctx, scope, observe_result)


class DefaultNextStepStep:
    """Phase 6.4.5 — production next_step-step.

    Delegates to :class:`app.cognitive.loop.steps.NextStepStepImpl`.
    """

    step_name: str = "next_step"

    def execute(self, ctx, scope):
        from app.cognitive.loop.steps.next_step import NextStepStepImpl

        return NextStepStepImpl().execute(ctx, scope)


def all_default_step_interceptors() -> dict[str, object]:
    """Map of step_name → default skeleton interceptor. Used by the
    property tests to assert the 10 canonical steps all have a
    skeleton wired."""
    return {
        "prepare_context": DefaultPrepareContextStep(),
        "retrieve": DefaultRetrieveStep(),
        "reason": DefaultReasonStep(),
        "plan": DefaultPlanStep(),
        "act": DefaultActStep(),
        "observe": DefaultObserveStep(),
        "verify": DefaultVerifyStep(),
        "update_memory": DefaultUpdateMemoryStep(),
        "reflect": DefaultReflectStep(),
        "next_step": DefaultNextStepStep(),
    }


__all__ = [
    "ActStep",
    "CognitiveLoop",
    "DefaultActStep",
    "DefaultCognitiveLoop",
    "DefaultNextStepStep",
    "DefaultObserveStep",
    "DefaultPlanStep",
    "DefaultPrepareContextStep",
    "DefaultReasonStep",
    "DefaultReflectStep",
    "DefaultRetrieveStep",
    "DefaultUpdateMemoryStep",
    "DefaultVerifyStep",
    "LoopStepInterceptor",
    "NextStepStep",
    "ObserveStep",
    "PlanStep",
    "PrepareContextStep",
    "ReasonStep",
    "ReflectStep",
    "RetrieveStep",
    "UpdateMemoryStep",
    "all_default_step_interceptors",
]


# ===========================================================================
# Phase 6.7 Commit 6.7.1 — Approval workflow substrate protocols.
# Per PHASE_06_7_DESIGN.md §1 + §9: substrate-only. Production impls
# (ApprovalQueueReaderImpl + ApprovalDeciderImpl) land in 6.7.2.
# ===========================================================================


_PHASE_67 = "6.7.2"


class ApprovalQueueReader(Protocol):
    """List pending loop_checkpoint rows awaiting human / auto approval.

    Production impl (Commit 6.7.2 ★) reads ``loop_checkpoint`` rows
    where ``awaiting_approval=TRUE`` AND no matching latest
    ``approval_decision`` row, filtered by tenant + optional role,
    with lazy on-read expiry applied per
    ``ConstraintEnvelope.approval_timeout_hours``. Capped at
    ``MAX_PENDING_APPROVALS_PER_TENANT``.

    Dormant-by-flag: when ``cognitive_approval_enabled`` is False
    (default), implementations return ``[]`` — they do NOT raise.
    """

    def list_pending(self, scope, role_filter): ...


class ApprovalDecider(Protocol):
    """Accept / reject / auto-decide a pending approval.

    Production impl (Commit 6.7.2 ★) writes one
    ``approval_decision`` row per call, emits the matching audit
    kind, signals ``BehaviouralAdaptationSink`` (6.7.4 wires that
    signal), and on ``approved`` sets
    ``loop_checkpoint.awaiting_approval=FALSE`` so the queue reader
    stops returning it.

    Dormant-by-flag: when ``cognitive_approval_enabled`` is False
    (default), implementations raise
    :class:`app.cognitive.loop.approval_models.ApprovalSubstrateDormant`.

    Cross-tenant guard (6.7.2 enforcement): raises
    :class:`CrossTenantApprovalRejected` when
    ``reviewer_role.tenant_id != checkpoint.tenant_id`` BEFORE
    writing the ``approval_decision`` row.
    """

    def decide(
        self,
        *,
        checkpoint_id: str,
        decision,
        reviewer_role_id: str,
        justification: str,
        scope,
    ): ...


# ===========================================================================
# Defaults — substrate skeletons, every method raises NotImplementedYet(6.7.2).
# Production impls land in Commit 6.7.2 ★.
# ===========================================================================


class DefaultApprovalQueueReader:
    """Skeleton ``ApprovalQueueReader``. Phase 6.7.2 wires the
    production implementation. Until then, every call raises
    :class:`NotImplementedYet(phase="6.7.2")`."""

    def list_pending(self, scope, role_filter):
        raise NotImplementedYet("ApprovalQueueReader.list_pending", phase=_PHASE_67)


class DefaultApprovalDecider:
    """Skeleton ``ApprovalDecider``. Phase 6.7.2 wires the production
    implementation including the cross-tenant guard +
    ``approval_decision`` write + audit emission. Until then, every
    call raises :class:`NotImplementedYet(phase="6.7.2")`."""

    def decide(
        self,
        *,
        checkpoint_id: str,
        decision,
        reviewer_role_id: str,
        justification: str,
        scope,
    ):
        raise NotImplementedYet("ApprovalDecider.decide", phase=_PHASE_67)
