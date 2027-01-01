"""Phase 6.4.5 — NextStepStepImpl tests."""

from __future__ import annotations

from app.cognitive.loop.models import (
    LoopContext,
    LoopIterationDecision,
    LoopStepName,
    LoopStepStatus,
)
from app.cognitive.loop.steps.next_step import NextStepStepImpl
from app.cognitive.protocols.tenant_scope import TenantScope


def _ctx_with_results(*statuses: str) -> LoopContext:
    return LoopContext(
        iteration_id="iter-next-001",
        tenant_id="t-next",
        goal_summary="next-step decision test",
        goal_context={"step_results": [{"status": s} for s in statuses]},
    )


def test_all_succeeded_returns_complete() -> None:
    step = NextStepStepImpl()
    result = step.execute(
        _ctx_with_results("succeeded", "succeeded", "succeeded"),
        TenantScope(tenant_id="t-next", user_id="u1"),
    )
    assert result.status == LoopStepStatus.SUCCEEDED
    assert result.metadata["decision"] == LoopIterationDecision.COMPLETE.value


def test_any_failed_returns_stall() -> None:
    step = NextStepStepImpl()
    result = step.execute(
        _ctx_with_results("succeeded", "failed", "succeeded"),
        TenantScope(tenant_id="t-next", user_id="u1"),
    )
    assert result.metadata["decision"] == LoopIterationDecision.STALL.value


def test_any_awaiting_approval_returns_escalate() -> None:
    step = NextStepStepImpl()
    result = step.execute(
        _ctx_with_results("succeeded", "awaiting_approval"),
        TenantScope(tenant_id="t-next", user_id="u1"),
    )
    assert result.metadata["decision"] == LoopIterationDecision.ESCALATE.value


def test_failed_wins_over_awaiting_approval() -> None:
    """FAILED short-circuits before AWAITING_APPROVAL since it's
    surfaced first by the linear scan. The decision matrix
    documents FAILED -> STALL as the dominant signal."""
    step = NextStepStepImpl()
    result = step.execute(
        _ctx_with_results("failed", "awaiting_approval"),
        TenantScope(tenant_id="t-next", user_id="u1"),
    )
    assert result.metadata["decision"] == LoopIterationDecision.STALL.value


def test_empty_step_results_returns_complete() -> None:
    """Edge case: no prior step_results means all succeeded by
    vacuous truth. Loop runner ensures step_results is populated
    in production; v1 is robust to the empty case."""
    step = NextStepStepImpl()
    result = step.execute(
        _ctx_with_results(),
        TenantScope(tenant_id="t-next", user_id="u1"),
    )
    assert result.metadata["decision"] == LoopIterationDecision.COMPLETE.value


def test_step_name() -> None:
    assert NextStepStepImpl().step_name == "next_step"
