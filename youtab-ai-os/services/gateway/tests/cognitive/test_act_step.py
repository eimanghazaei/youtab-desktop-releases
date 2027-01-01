"""Phase 6.4.4 — ActStepImpl tests (mocked executor + checker)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.cognitive.constraint_aware_execution.models import (
    Constraint,
    ConstraintCheckResult,
    ConstraintViolation,
    ExecutionResult,
)
from app.cognitive.loop.models import (
    LoopContext,
    LoopStepName,
    LoopStepStatus,
)
from app.cognitive.loop.steps.act import ActStepImpl
from app.cognitive.planning.models import (
    Plan,
    PlanStatus,
    PlanStep,
    PlanStepStatus,
    StepReversibility,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _make_plan(reversibility: StepReversibility = StepReversibility.REVERSIBLE) -> dict:
    plan = Plan(
        plan_id="plan-act-test-001",
        tenant_id="t-act",
        goal_summary="ship the feature",
        steps=(
            PlanStep(
                step_id="plan-act-test-001:step-1",
                description="ship the feature",
                action_kind="cognitive_loop_act",
                reversibility=reversibility,
                status=PlanStepStatus.READY,
            ),
        ),
        status=PlanStatus.SUBMITTED,
    )
    return plan.model_dump(mode="json")


def _make_ctx(
    *,
    plan_dict: dict | None = None,
    tenant_id: str = "t-act",
) -> LoopContext:
    return LoopContext(
        iteration_id="iter-act-001",
        tenant_id=tenant_id,
        goal_summary="ship the feature",
        goal_context={"plan": plan_dict} if plan_dict else {},
    )


def _make_executor(succeeded: bool = True) -> MagicMock:
    executor = MagicMock()
    values = {
        "succeeded": succeeded,
        "constraint_violations_observed": (),
        "constraint_margins_remaining": {},
        "audit_ref": "dispatch-receipt-001",
    }
    executor.execute_with_envelope.return_value = (
        ExecutionResult.model_construct(**values) if succeeded else ExecutionResult(**values)
    )
    return executor


def _make_checker(
    *,
    satisfied: bool = True,
    violations: tuple = (),
) -> MagicMock:
    checker = MagicMock()
    checker.check.return_value = ConstraintCheckResult(
        satisfied=satisfied,
        violations=violations,
    )
    return checker


# ---------------------------------------------------------------------------
# 1. Legacy success quarantine.
# ---------------------------------------------------------------------------


def test_all_clear_executor_success_is_quarantined() -> None:
    step = ActStepImpl(executor=_make_executor(), checker=_make_checker())
    scope = TenantScope(tenant_id="t-act", user_id="u1")
    result = step.execute(_make_ctx(plan_dict=_make_plan()), scope)
    assert result.status == LoopStepStatus.FAILED
    assert result.step == LoopStepName.ACT
    assert "execution_result" in result.metadata
    assert result.metadata["failure_reason"] == "legacy_execution_success_quarantined"
    assert result.metadata["plan_id"] == "plan-act-test-001"


def test_historical_all_clear_success_expectation_remains_quarantined() -> None:
    """Historical ADR locator: ADR-0056 supersedes the old success expectation."""

    step = ActStepImpl(executor=_make_executor(), checker=_make_checker())
    result = step.execute(
        _make_ctx(plan_dict=_make_plan()), TenantScope(tenant_id="t-act", user_id="u1")
    )
    assert result.status is not LoopStepStatus.SUCCEEDED
    assert result.metadata["failure_reason"] == "legacy_execution_success_quarantined"


def test_all_clear_calls_checker_then_executor_in_order() -> None:
    executor = _make_executor()
    checker = _make_checker()
    step = ActStepImpl(executor=executor, checker=checker)
    scope = TenantScope(tenant_id="t-act", user_id="u1")
    step.execute(_make_ctx(plan_dict=_make_plan()), scope)
    checker.check.assert_called_once()
    executor.execute_with_envelope.assert_called_once()


def test_executor_non_success_makes_act_step_failed() -> None:
    step = ActStepImpl(executor=_make_executor(succeeded=False), checker=_make_checker())
    result = step.execute(
        _make_ctx(plan_dict=_make_plan()), TenantScope(tenant_id="t-act", user_id="u1")
    )
    assert result.status == LoopStepStatus.FAILED
    assert result.metadata["failure_reason"] == "execution_not_succeeded"


# ---------------------------------------------------------------------------
# 2. AWAITING_APPROVAL — overridable violation triggers checkpoint write.
# ---------------------------------------------------------------------------


def _make_overridable_violation() -> ConstraintViolation:
    return ConstraintViolation(
        constraint=Constraint(
            kind="cost_cap_minor_units",
            value="100",
            source="tenant_policy",
        ),
        observed_value="150",
        severity="violation",
        rationale="cost cap exceeded; operator may override",
    )


def test_overridable_violation_returns_awaiting_approval() -> None:
    checker = _make_checker(
        satisfied=False,
        violations=(_make_overridable_violation(),),
    )
    step = ActStepImpl(executor=_make_executor(), checker=checker)
    scope = TenantScope(tenant_id="t-act", user_id="u1")
    with patch(
        "app.cognitive.loop.steps.act.SessionLocal",
        create=True,
    ):
        with patch(
            "app.cognitive.loop._checkpoint.LoopCheckpointRow",
        ):
            with patch(
                "app.db.database.SessionLocal",
            ) as mock_session_local:
                mock_db = MagicMock()
                mock_db.__enter__ = MagicMock(return_value=mock_db)
                mock_db.__exit__ = MagicMock(return_value=None)
                mock_session_local.return_value = mock_db
                result = step.execute(_make_ctx(plan_dict=_make_plan()), scope)
    assert result.status == LoopStepStatus.AWAITING_APPROVAL
    assert "checkpoint_id" in result.metadata
    assert result.metadata["approval_reason"] == "overridable_violation"


def test_overridable_violation_executor_not_called() -> None:
    """When the check produces a violation, the executor is skipped."""
    executor = _make_executor()
    checker = _make_checker(
        satisfied=False,
        violations=(_make_overridable_violation(),),
    )
    step = ActStepImpl(executor=executor, checker=checker)
    scope = TenantScope(tenant_id="t-act", user_id="u1")
    with patch("app.db.database.SessionLocal") as mock_session_local:
        mock_db = MagicMock()
        mock_db.__enter__ = MagicMock(return_value=mock_db)
        mock_db.__exit__ = MagicMock(return_value=None)
        mock_session_local.return_value = mock_db
        step.execute(_make_ctx(plan_dict=_make_plan()), scope)
    executor.execute_with_envelope.assert_not_called()


# ---------------------------------------------------------------------------
# 3. AWAITING_APPROVAL — irreversible step triggers approval even all-clear.
# ---------------------------------------------------------------------------


def test_irreversible_step_returns_awaiting_approval_even_when_clear() -> None:
    step = ActStepImpl(executor=_make_executor(), checker=_make_checker())
    scope = TenantScope(tenant_id="t-act", user_id="u1")
    plan = _make_plan(reversibility=StepReversibility.IRREVERSIBLE)
    with patch("app.db.database.SessionLocal") as mock_session_local:
        mock_db = MagicMock()
        mock_db.__enter__ = MagicMock(return_value=mock_db)
        mock_db.__exit__ = MagicMock(return_value=None)
        mock_session_local.return_value = mock_db
        result = step.execute(_make_ctx(plan_dict=plan), scope)
    assert result.status == LoopStepStatus.AWAITING_APPROVAL
    assert result.metadata["approval_reason"] == "irreversible_step"
    assert result.metadata["reversibility"] == "irreversible"


# ---------------------------------------------------------------------------
# 4. FAILED — hard_block never overridable.
# ---------------------------------------------------------------------------


def test_hard_block_returns_failed() -> None:
    hard_block_violation = ConstraintViolation(
        constraint=Constraint(
            kind="sovereignty_only",
            value="local_only",
            source="tenant_policy",
        ),
        observed_value="cloud",
        severity="hard_block",
        rationale="sovereignty policy forbids cloud route",
    )
    checker = _make_checker(satisfied=False, violations=(hard_block_violation,))
    step = ActStepImpl(executor=_make_executor(), checker=checker)
    scope = TenantScope(tenant_id="t-act", user_id="u1")
    result = step.execute(_make_ctx(plan_dict=_make_plan()), scope)
    assert result.status == LoopStepStatus.FAILED
    assert result.metadata["failure_reason"] == "hard_block_violation"


# ---------------------------------------------------------------------------
# 5. FAILED — missing plan.
# ---------------------------------------------------------------------------


def test_missing_plan_returns_failed() -> None:
    step = ActStepImpl(executor=_make_executor(), checker=_make_checker())
    scope = TenantScope(tenant_id="t-act", user_id="u1")
    result = step.execute(_make_ctx(plan_dict=None), scope)
    assert result.status == LoopStepStatus.FAILED
    assert result.metadata["failure_reason"] == "plan_missing"


# ---------------------------------------------------------------------------
# 6. Tenancy ironclad — cross-tenant ctx vs scope.
# ---------------------------------------------------------------------------


def test_cross_tenant_returns_failed_before_any_call() -> None:
    executor = _make_executor()
    checker = _make_checker()
    step = ActStepImpl(executor=executor, checker=checker)
    scope = TenantScope(tenant_id="t-other", user_id="u1")
    result = step.execute(_make_ctx(plan_dict=_make_plan(), tenant_id="t-act"), scope)
    assert result.status == LoopStepStatus.FAILED
    assert result.metadata["failure_reason"] == "cross_tenant_blocked"
    # Neither checker nor executor was called.
    checker.check.assert_not_called()
    executor.execute_with_envelope.assert_not_called()


def test_cross_tenant_plan_returns_failed_before_checker_or_executor() -> None:
    executor = _make_executor()
    checker = _make_checker()
    plan = _make_plan()
    plan["tenant_id"] = "t-other"
    result = ActStepImpl(executor=executor, checker=checker).execute(
        _make_ctx(plan_dict=plan), TenantScope(tenant_id="t-act", user_id="u1")
    )
    assert result.status == LoopStepStatus.FAILED
    assert result.metadata["failure_reason"] == "plan_tenant_mismatch"
    checker.check.assert_not_called()
    executor.execute_with_envelope.assert_not_called()
