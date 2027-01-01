"""Phase 6.4.4 — ObserveStepImpl tests."""

from __future__ import annotations

from app.cognitive.loop.models import (
    LoopContext,
    LoopStepName,
    LoopStepStatus,
)
from app.cognitive.loop.steps.observe import ObserveStepImpl
from app.cognitive.protocols.tenant_scope import TenantScope


def _make_ctx(act_result: dict | None = None) -> LoopContext:
    return LoopContext(
        iteration_id="iter-observe-001",
        tenant_id="t-observe",
        goal_summary="observe outcome",
        goal_context={"act_result": act_result} if act_result is not None else {},
    )


def _canned_act_result(succeeded: bool = True) -> dict:
    return {
        "plan_id": "plan-x",
        "plan_step_id": "plan-x:step-1",
        "action_kind": "cognitive_loop_act",
        "envelope_id": "env-iter-observe-001",
        "violations_observed": 0,
        "execution_result": {
            "succeeded": succeeded,
            "constraint_violations_observed": [],
            "constraint_margins_remaining": {"cost_cap": 50.0},
            "audit_ref": "test_audit_xyz",
        },
        "durable_execution_proof": {
            "action_digest": "a" * 64,
            "intent_id": "intent-x",
            "intent_digest": "b" * 64,
            "dispatch_receipt_id": "dispatch-x",
            "dispatch_receipt_digest": "c" * 64,
            "postcondition_receipt_id": "postcondition-x",
            "postcondition_receipt_digest": "d" * 64,
            "verifier_id": "verifier-x",
            "verifier_version": "1.0",
            "verifier_policy_version": "policy-v1",
            "verified_at": "2026-08-19T10:00:00+00:00",
        },
    }


# ---------------------------------------------------------------------------
# Happy path.
# ---------------------------------------------------------------------------


def test_observe_returns_succeeded() -> None:
    step = ObserveStepImpl()
    scope = TenantScope(tenant_id="t-observe", user_id="u1")
    result = step.execute(_make_ctx(_canned_act_result()), scope)
    assert result.status == LoopStepStatus.SUCCEEDED
    assert result.step == LoopStepName.OBSERVE


def test_observed_outcome_captures_act_result_fields() -> None:
    step = ObserveStepImpl()
    scope = TenantScope(tenant_id="t-observe", user_id="u1")
    result = step.execute(_make_ctx(_canned_act_result(succeeded=True)), scope)
    outcome = result.metadata["observed_outcome"]
    assert outcome["succeeded"] is False
    assert outcome["violations_observed"] == 0
    assert outcome["constraint_margins_remaining"] == {"cost_cap": 50.0}
    assert outcome["audit_ref"] == "test_audit_xyz"
    assert outcome["plan_step_id"] == "plan-x:step-1"
    assert outcome["action_kind"] == "cognitive_loop_act"
    assert outcome["observation_kind"] == "legacy_execution_success_quarantined"


def test_observed_outcome_threads_failure() -> None:
    step = ObserveStepImpl()
    scope = TenantScope(tenant_id="t-observe", user_id="u1")
    result = step.execute(_make_ctx(_canned_act_result(succeeded=False)), scope)
    assert result.metadata["observed_outcome"]["succeeded"] is False


# ---------------------------------------------------------------------------
# Missing act-result — observe still returns SUCCEEDED with sentinel.
# ---------------------------------------------------------------------------


def test_missing_act_result_returns_succeeded_with_sentinel() -> None:
    step = ObserveStepImpl()
    scope = TenantScope(tenant_id="t-observe", user_id="u1")
    result = step.execute(_make_ctx(act_result=None), scope)
    assert result.status == LoopStepStatus.SUCCEEDED
    outcome = result.metadata["observed_outcome"]
    assert outcome["succeeded"] is False
    assert outcome["observation_kind"] == "no_act_result_available"
    assert outcome["audit_ref"] is None


def test_synthetic_executor_success_without_durable_proof_is_not_observed_as_success() -> None:
    canned = _canned_act_result(succeeded=True)
    canned.pop("durable_execution_proof")
    result = ObserveStepImpl().execute(
        _make_ctx(canned), TenantScope(tenant_id="t-observe", user_id="u1")
    )
    assert result.metadata["observed_outcome"]["succeeded"] is False
    assert (
        result.metadata["observed_outcome"]["observation_kind"]
        == "legacy_execution_success_quarantined"
    )


def test_forged_proof_shape_never_enables_positive_observation() -> None:
    result = ObserveStepImpl().execute(
        _make_ctx(_canned_act_result(succeeded=True)),
        TenantScope(tenant_id="t-observe", user_id="u1"),
    )
    assert result.metadata["observed_outcome"]["succeeded"] is False
    assert (
        result.metadata["observed_outcome"]["observation_kind"]
        == "legacy_execution_success_quarantined"
    )
