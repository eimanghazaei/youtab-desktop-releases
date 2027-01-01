"""Phase 6.4.3 — PlanStepImpl tests (v1 single-step plan)."""

from __future__ import annotations

from app.cognitive.loop.models import (
    LoopContext,
    LoopStepName,
    LoopStepStatus,
)
from app.cognitive.loop.steps.plan import PlanStepImpl
from app.cognitive.protocols.tenant_scope import TenantScope


def _make_ctx(goal: str = "draft the release notes") -> LoopContext:
    return LoopContext(
        iteration_id="iter-plan-001",
        tenant_id="t-plan",
        goal_summary=goal,
    )


# ---------------------------------------------------------------------------
# Happy path.
# ---------------------------------------------------------------------------


def test_execute_returns_succeeded() -> None:
    step = PlanStepImpl()
    scope = TenantScope(tenant_id="t-plan", user_id="u1")
    result = step.execute(_make_ctx(), scope)
    assert result.status == LoopStepStatus.SUCCEEDED
    assert result.step == LoopStepName.PLAN


def test_execute_output_summary_is_single_step_path() -> None:
    step = PlanStepImpl()
    scope = TenantScope(tenant_id="t-plan", user_id="u1")
    result = step.execute(_make_ctx(), scope)
    assert result.output_summary == "single-step path"


def test_execute_emits_plan_with_exactly_one_step() -> None:
    step = PlanStepImpl()
    scope = TenantScope(tenant_id="t-plan", user_id="u1")
    result = step.execute(_make_ctx(), scope)
    assert result.metadata["plan_step_count"] == 1


def test_plan_step_description_matches_goal_summary() -> None:
    step = PlanStepImpl()
    scope = TenantScope(tenant_id="t-plan", user_id="u1")
    result = step.execute(_make_ctx(goal="finalize the brief"), scope)
    plan_dict = result.metadata["plan"]
    assert plan_dict["goal_summary"] == "finalize the brief"
    assert plan_dict["steps"][0]["description"] == "finalize the brief"


def test_plan_status_is_submitted() -> None:
    step = PlanStepImpl()
    scope = TenantScope(tenant_id="t-plan", user_id="u1")
    result = step.execute(_make_ctx(), scope)
    plan_dict = result.metadata["plan"]
    assert plan_dict["status"] == "submitted"


def test_plan_step_is_reversible_and_ready() -> None:
    step = PlanStepImpl()
    scope = TenantScope(tenant_id="t-plan", user_id="u1")
    result = step.execute(_make_ctx(), scope)
    plan_dict = result.metadata["plan"]
    one_step = plan_dict["steps"][0]
    assert one_step["reversibility"] == "reversible"
    assert one_step["status"] == "ready"
    assert one_step["action_kind"] == "cognitive_loop_act"


def test_plan_id_threads_into_metadata() -> None:
    step = PlanStepImpl()
    scope = TenantScope(tenant_id="t-plan", user_id="u1")
    result = step.execute(_make_ctx(), scope)
    plan_id = result.metadata["plan_id"]
    assert plan_id.startswith("plan-iter-plan-001-")
    # plan_id also embedded in plan dict.
    assert result.metadata["plan"]["plan_id"] == plan_id


def test_plan_step_no_dependencies() -> None:
    """V1 single-step plan has zero dependency edges."""
    step = PlanStepImpl()
    scope = TenantScope(tenant_id="t-plan", user_id="u1")
    result = step.execute(_make_ctx(), scope)
    assert result.metadata["plan"]["dependencies"] == []


# ---------------------------------------------------------------------------
# DefaultPlanStep protocol delegation.
# ---------------------------------------------------------------------------


def test_default_plan_step_delegates_to_impl() -> None:
    """The protocols.py DefaultPlanStep must produce the same result
    shape as the steps.PlanStepImpl it delegates to."""
    from app.cognitive.loop.protocols import DefaultPlanStep

    default = DefaultPlanStep()
    scope = TenantScope(tenant_id="t-plan", user_id="u1")
    result = default.execute(_make_ctx(), scope)
    assert result.status == LoopStepStatus.SUCCEEDED
    assert result.step == LoopStepName.PLAN
    assert result.output_summary == "single-step path"
