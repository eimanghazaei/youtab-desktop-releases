"""Phase 6.4.5 — RetrieveStepImpl tests."""

from __future__ import annotations

from app.cognitive.loop.models import (
    LoopContext,
    LoopStepName,
    LoopStepStatus,
)
from app.cognitive.loop.steps.retrieve import RetrieveStepImpl
from app.cognitive.protocols.tenant_scope import TenantScope


def _ctx() -> LoopContext:
    return LoopContext(
        iteration_id="iter-retrieve-001",
        tenant_id="t-retrieve",
        goal_summary="retrieve test",
    )


def test_execute_returns_succeeded() -> None:
    step = RetrieveStepImpl()
    result = step.execute(_ctx(), TenantScope(tenant_id="t-retrieve", user_id="u1"))
    assert result.status == LoopStepStatus.SUCCEEDED
    assert result.step == LoopStepName.RETRIEVE


def test_recall_intent_captured() -> None:
    step = RetrieveStepImpl()
    result = step.execute(_ctx(), TenantScope(tenant_id="t-retrieve", user_id="u1"))
    intent = result.metadata["recall_intent"]
    assert intent["tenant_id"] == "t-retrieve"
    assert intent["category"] == "reflective_memory"
    assert intent["limit"] == 8
    assert intent["horizon_days"] == 7
    assert intent["phase_6_5_will_execute"] is True


def test_deferred_to_phase_6_5() -> None:
    step = RetrieveStepImpl()
    result = step.execute(_ctx(), TenantScope(tenant_id="t-retrieve", user_id="u1"))
    assert result.metadata["deferred_to_phase"] == "6.5"
    assert result.metadata["recall_hits_count"] == 0
