"""Phase 6.4.5 — UpdateMemoryStepImpl tests."""

from __future__ import annotations

from unittest.mock import patch

from app.cognitive.loop.models import (
    LoopContext,
    LoopStepName,
    LoopStepStatus,
)
from app.cognitive.loop.steps.update_memory import UpdateMemoryStepImpl
from app.cognitive.protocols.tenant_scope import TenantScope


def _ctx() -> LoopContext:
    return LoopContext(
        iteration_id="iter-update-001",
        tenant_id="t-update",
        goal_summary="update memory test",
    )


def test_execute_returns_succeeded_when_flag_on() -> None:
    step = UpdateMemoryStepImpl()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        result = step.execute(_ctx(), TenantScope(tenant_id="t-update", user_id="u1"))
    assert result.status == LoopStepStatus.SUCCEEDED
    assert result.step == LoopStepName.UPDATE_MEMORY
    assert result.metadata["flag_off_skip"] is False


def test_memory_event_intent_captured_when_flag_on() -> None:
    step = UpdateMemoryStepImpl()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        result = step.execute(_ctx(), TenantScope(tenant_id="t-update", user_id="u1"))
    intent = result.metadata["memory_event_intent"]
    assert intent["tenant_id"] == "t-update"
    assert intent["kind"] == "episodic"
    assert intent["importance_hint"] == 0.6
    assert "cognitive_loop" in intent["tags"]
    assert intent["provenance"]["iteration_id"] == "iter-update-001"


def test_flag_off_sets_skip_marker() -> None:
    step = UpdateMemoryStepImpl()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        result = step.execute(_ctx(), TenantScope(tenant_id="t-update", user_id="u1"))
    assert result.status == LoopStepStatus.SUCCEEDED
    assert result.metadata["flag_off_skip"] is True
    assert "flag_off" in result.output_summary


def test_deferred_to_phase_6_5() -> None:
    step = UpdateMemoryStepImpl()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        result = step.execute(_ctx(), TenantScope(tenant_id="t-update", user_id="u1"))
    assert result.metadata["deferred_to_phase"] == "6.5"
