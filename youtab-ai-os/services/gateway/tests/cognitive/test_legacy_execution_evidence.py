"""Adversarial tests for the legacy executor success quarantine."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from app.cognitive.constraint_aware_execution.evidence import (
    LegacyExecutionSuccessQuarantinedError,
    refuse_legacy_execution_success,
)
from app.cognitive.constraint_aware_execution.models import (
    ConstraintCheckResult,
    ConstraintEnvelope,
    ExecutionResult,
)
from app.cognitive.constraint_aware_execution.protocols import DefaultConstraintAwareExecutor
from app.cognitive.loop.models import (
    ALL_LOOP_STEPS,
    LoopContext,
    LoopIterationDecision,
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)
from app.cognitive.loop.runner import LoopRunner
from app.cognitive.loop.steps.act import ActStepImpl
from app.cognitive.planning.models import (
    Plan,
    PlanStatus,
    PlanStep,
    PlanStepStatus,
    StepReversibility,
)
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope

NOW = datetime(2026, 8, 19, 12, 0, tzinfo=UTC)
TENANT = "tenant-legacy"
USER = "user-legacy"


def _fabricated_success(**claims: object) -> ExecutionResult:
    """Bypass model validation as a compromised caller could."""

    return ExecutionResult.model_construct(
        succeeded=True,
        constraint_violations_observed=(),
        constraint_margins_remaining={},
        audit_ref="fabricated-dispatch-receipt",
        **claims,
    )


def _context(
    *, iteration_id: str = "iteration-current", extra_goal_context: dict | None = None
) -> LoopContext:
    plan = Plan(
        plan_id="plan-legacy",
        tenant_id=TENANT,
        goal_summary="send message",
        steps=(
            PlanStep(
                step_id="plan-legacy:step-1",
                description="send the approved message",
                action_kind="outbound-message",
                reversibility=StepReversibility.REVERSIBLE,
                status=PlanStepStatus.READY,
            ),
        ),
        status=PlanStatus.SUBMITTED,
    )
    return LoopContext(
        iteration_id=iteration_id,
        tenant_id=TENANT,
        user_id=USER,
        goal_summary="send message",
        constraint_envelope=ConstraintEnvelope(
            envelope_id="envelope-legacy",
            tenant_id=TENANT,
            policy_epoch="policy-v7",
            traceable_to="approval:decision-legacy",
        ),
        goal_context={
            "plan": plan.model_dump(mode="json"),
            **(extra_goal_context or {}),
        },
    )


def _act(execution: ExecutionResult) -> LoopStepResult:
    executor = MagicMock()
    executor.execute_with_envelope.return_value = execution
    checker = MagicMock()
    checker.check.return_value = ConstraintCheckResult(satisfied=True)
    return ActStepImpl(executor=executor, checker=checker).execute(
        _context(), TenantScope(tenant_id=TENANT, user_id=USER)
    )


class _Step:
    def __init__(
        self, step: LoopStepName, status: LoopStepStatus, metadata: dict | None = None
    ) -> None:
        self.step = step
        self.status = status
        self.metadata = metadata or {}

    def execute(self, ctx, scope):
        del scope
        return LoopStepResult(
            iteration_id=ctx.iteration_id,
            step=self.step,
            status=self.status,
            started_at=NOW,
            completed_at=NOW,
            metadata=self.metadata,
        )


class _FakeSession:
    def __init__(self) -> None:
        self.added: list[Any] = []

    def add(self, value: Any) -> None:
        self.added.append(value)

    def commit(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


def _runner(act: object) -> LoopRunner:
    steps = {step: _Step(step, LoopStepStatus.SUCCEEDED) for step in ALL_LOOP_STEPS}
    return LoopRunner(
        prepare_context=steps[LoopStepName.PREPARE_CONTEXT],
        retrieve=steps[LoopStepName.RETRIEVE],
        reason=steps[LoopStepName.REASON],
        plan=steps[LoopStepName.PLAN],
        act=act,
        observe=steps[LoopStepName.OBSERVE],
        update_memory=steps[LoopStepName.UPDATE_MEMORY],
        reflect=steps[LoopStepName.REFLECT],
        next_step=steps[LoopStepName.NEXT_STEP],
    )


def test_fully_fabricated_self_consistent_journal_still_fails_closed() -> None:
    fabricated_rows = {
        "intent_digest": "4" * 64,
        "dispatch_receipt_digest": "5" * 64,
        "postcondition_receipt_digest": "6" * 64,
        "verifier_name": "independent-looking-verifier",
        "terminal_outcome": "applied",
        "postcondition_outcome": "verified",
    }
    with patch("app.db.database.SessionLocal") as session_local:
        result = _act(_fabricated_success(fabricated_journal=fabricated_rows))
    assert result.status is LoopStepStatus.FAILED
    assert result.metadata["failure_reason"] == "legacy_execution_success_quarantined"
    session_local.assert_not_called()


def test_arbitrary_intent_digest_cannot_authorize_legacy_success() -> None:
    result = _act(_fabricated_success(intent_digest="4" * 64))
    assert result.status is LoopStepStatus.FAILED
    assert result.metadata["failure_reason"] == "legacy_execution_success_quarantined"


def test_cross_agent_run_and_authority_proof_cannot_authorize_legacy_success() -> None:
    claims = {
        "actor_id": "actor-other",
        "agent_id": "agent-other",
        "goal_run_id": "run-stale",
        "authority_epoch": "authority-old",
        "effect_kind": "different-effect",
        "schema_id": "different-schema",
    }
    result = _act(_fabricated_success(fabricated_binding=claims))
    assert result.status is LoopStepStatus.FAILED
    assert result.metadata["failure_reason"] == "legacy_execution_success_quarantined"


def test_act_never_returns_succeeded_from_execution_result() -> None:
    result = _act(_fabricated_success())
    assert result.status is LoopStepStatus.FAILED
    assert result.metadata["fail_closed_marker"]["trigger"] == (
        "legacy_execution_success_quarantined"
    )


def test_typed_executor_failure_remains_typed_and_visible() -> None:
    result = _act(ExecutionResult(succeeded=False, audit_ref="typed-failure"))
    assert result.status is LoopStepStatus.FAILED
    assert result.metadata["failure_reason"] == "execution_not_succeeded"
    assert result.metadata["execution_result"]["audit_ref"] == "typed-failure"


def test_execution_result_constructor_refuses_success() -> None:
    with pytest.raises(Exception, match="legacy_execution_success_quarantined"):
        ExecutionResult(succeeded=True, audit_ref="synthetic")


def test_quarantine_helper_refuses_validation_bypassed_success() -> None:
    with pytest.raises(
        LegacyExecutionSuccessQuarantinedError,
        match="legacy_execution_success_quarantined",
    ):
        refuse_legacy_execution_success(_fabricated_success())


def test_loop_never_completes_from_injected_act_success() -> None:
    with patch("app.db.database.SessionLocal", return_value=_FakeSession()):
        result = _runner(_Step(LoopStepName.ACT, LoopStepStatus.SUCCEEDED)).iterate(
            _context(), TenantScope(tenant_id=TENANT, user_id=USER)
        )
    assert result.decision is LoopIterationDecision.STALL
    assert result.step_results[-1].metadata["failure_reason"] == ("legacy_act_success_quarantined")


def test_stale_act_step_result_identity_cannot_advance_active_run() -> None:
    class StaleAct:
        def execute(self, ctx, scope):
            del ctx, scope
            return LoopStepResult(
                iteration_id="iteration-old",
                step=LoopStepName.ACT,
                status=LoopStepStatus.SUCCEEDED,
                started_at=NOW,
                completed_at=NOW,
            )

    with patch("app.db.database.SessionLocal", return_value=_FakeSession()):
        result = _runner(StaleAct()).iterate(
            _context(), TenantScope(tenant_id=TENANT, user_id=USER)
        )
    assert result.decision is LoopIterationDecision.STALL
    assert result.step_results[-1].metadata["failure_reason"] == ("step_result_identity_mismatch")


def test_skipped_act_with_forged_observation_cannot_complete_or_reflect_positive() -> None:
    forged = {
        "succeeded": True,
        "violations_observed": 0,
        "action_kind": "outbound-message",
        "observation_kind": "forged_positive",
    }
    with patch("app.db.database.SessionLocal", return_value=_FakeSession()):
        result = _runner(_Step(LoopStepName.ACT, LoopStepStatus.SKIPPED)).iterate(
            _context(extra_goal_context={"observed_outcome": forged}),
            TenantScope(tenant_id=TENANT, user_id=USER),
        )
    assert result.decision is LoopIterationDecision.STALL
    assert result.step_results[-1].step is LoopStepName.ACT
    assert result.step_results[-1].status is LoopStepStatus.FAILED
    assert result.step_results[-1].metadata["failure_reason"] == ("legacy_act_skipped_quarantined")
    assert all(step.step is not LoopStepName.REFLECT for step in result.step_results)
    assert all(
        step.metadata.get("reflection_row_intent", {}).get("outcome") != "succeeded"
        for step in result.step_results
    )


def test_runner_rejects_reflection_not_bound_to_current_observe() -> None:
    observed = {
        "succeeded": False,
        "violations_observed": 0,
        "action_kind": "outbound-message",
        "observation_kind": "current_failure",
    }
    observe = _Step(
        LoopStepName.OBSERVE,
        LoopStepStatus.SUCCEEDED,
        metadata={"observed_outcome": observed},
    )
    forged_reflect = _Step(
        LoopStepName.REFLECT,
        LoopStepStatus.SUCCEEDED,
        metadata={
            "reflection_row_intent": {
                "outcome": "succeeded",
                "would_repeat": True,
                "metadata": {"observed_outcome": {**observed, "succeeded": True}},
            }
        },
    )
    runner = LoopRunner(observe=observe, reflect=forged_reflect)
    with (
        patch(
            "app.cognitive.loop.runner.ALL_LOOP_STEPS",
            (LoopStepName.OBSERVE, LoopStepName.REFLECT),
        ),
        patch("app.db.database.SessionLocal", return_value=_FakeSession()),
    ):
        result = runner.iterate(_context(), TenantScope(tenant_id=TENANT, user_id=USER))
    assert result.decision is LoopIterationDecision.STALL
    assert result.step_results[-1].metadata["failure_reason"] == (
        "legacy_reflection_not_bound_to_current_observe"
    )


def test_default_legacy_executor_remains_a_loud_refusal() -> None:
    with pytest.raises(NotImplementedYet):
        DefaultConstraintAwareExecutor().execute_with_envelope(None, None, None)
