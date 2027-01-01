"""Phase 6.4.5 — ReflectStepImpl tests."""

from __future__ import annotations

from app.cognitive.loop.models import (
    LoopContext,
    LoopStepName,
    LoopStepResult,
    LoopStepStatus,
)
from app.cognitive.loop.steps.reflect import ReflectStepImpl
from app.cognitive.protocols.tenant_scope import TenantScope


def _ctx_with_outcome(succeeded: bool, violations: int = 0) -> LoopContext:
    return LoopContext(
        iteration_id="iter-reflect-001",
        tenant_id="t-reflect",
        goal_summary="reflect test",
        goal_context={
            "observed_outcome": {
                "succeeded": succeeded,
                "violations_observed": violations,
                "action_kind": "cognitive_loop_act",
                "audit_ref": "test_audit_ref",
                "plan_step_id": "plan-x:step-1",
                "observation_kind": "act_result_observed",
            }
        },
    )


def test_execute_returns_succeeded() -> None:
    step = ReflectStepImpl()
    result = step.execute(_ctx_with_outcome(True), TenantScope(tenant_id="t-reflect", user_id="u1"))
    assert result.status == LoopStepStatus.SUCCEEDED
    assert result.step == LoopStepName.REFLECT


def test_reflection_row_intent_on_success() -> None:
    """Preloaded positive context is stale input, never current truth."""
    step = ReflectStepImpl()
    result = step.execute(_ctx_with_outcome(True), TenantScope(tenant_id="t-reflect", user_id="u1"))
    intent = result.metadata["reflection_row_intent"]
    assert intent["tenant_id"] == "t-reflect"
    assert intent["action_class"] == "loop_iteration"
    assert intent["outcome"] == "failed"
    assert intent["would_repeat"] is False
    assert intent["intended_outcome"] == "reflect test"
    assert "current_runner_observation_missing" in intent["lessons_pii_redacted"]


def test_reflection_row_intent_on_failure() -> None:
    step = ReflectStepImpl()
    result = step.execute(
        _ctx_with_outcome(False, violations=2), TenantScope(tenant_id="t-reflect", user_id="u1")
    )
    intent = result.metadata["reflection_row_intent"]
    assert intent["outcome"] == "failed"
    assert intent["would_repeat"] is False
    assert "current_runner_observation_missing" in intent["lessons_pii_redacted"]


def test_deferred_to_phase_6_5() -> None:
    step = ReflectStepImpl()
    result = step.execute(_ctx_with_outcome(True), TenantScope(tenant_id="t-reflect", user_id="u1"))
    assert result.metadata["deferred_to_phase"] == "6.5"


def _observe_result(*, iteration_id: str, succeeded: bool) -> LoopStepResult:
    return LoopStepResult(
        iteration_id=iteration_id,
        step=LoopStepName.OBSERVE,
        status=LoopStepStatus.SUCCEEDED,
        started_at=_ctx_with_outcome(False).started_at,
        completed_at=_ctx_with_outcome(False).started_at,
        metadata={
            "observed_outcome": {
                "succeeded": succeeded,
                "violations_observed": 0,
                "action_kind": "outbound-message",
                "observation_kind": "injected",
            }
        },
    )


def test_current_negative_observe_result_overrides_stale_positive_context() -> None:
    ctx = _ctx_with_outcome(True)
    result = ReflectStepImpl().execute_from_observation(
        ctx,
        TenantScope(tenant_id="t-reflect", user_id="u1"),
        _observe_result(iteration_id=ctx.iteration_id, succeeded=False),
    )
    intent = result.metadata["reflection_row_intent"]
    assert intent["outcome"] == "failed"
    assert intent["would_repeat"] is False
    assert intent["metadata"]["observed_outcome"]["succeeded"] is False


def test_stale_observe_result_cannot_supply_current_reflection_truth() -> None:
    ctx = _ctx_with_outcome(True)
    result = ReflectStepImpl().execute_from_observation(
        ctx,
        TenantScope(tenant_id="t-reflect", user_id="u1"),
        _observe_result(iteration_id="older-iteration", succeeded=True),
    )
    intent = result.metadata["reflection_row_intent"]
    assert intent["outcome"] == "failed"
    assert intent["would_repeat"] is False
    assert intent["metadata"]["observed_outcome"]["observation_kind"] == (
        "current_runner_observation_missing"
    )


def test_current_legacy_positive_observe_claim_is_quarantined_before_learning() -> None:
    ctx = _ctx_with_outcome(False)
    result = ReflectStepImpl().execute_from_observation(
        ctx,
        TenantScope(tenant_id="t-reflect", user_id="u1"),
        _observe_result(iteration_id=ctx.iteration_id, succeeded=True),
    )
    intent = result.metadata["reflection_row_intent"]
    assert intent["outcome"] == "failed"
    assert intent["would_repeat"] is False
    assert intent["metadata"]["observed_outcome"]["observation_kind"] == (
        "legacy_positive_observation_quarantined"
    )
