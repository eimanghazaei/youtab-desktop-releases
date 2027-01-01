"""Phase 6.4.5 — PrepareContextStepImpl tests."""

from __future__ import annotations

from app.cognitive.loop.models import (
    LoopContext,
    LoopStepName,
    LoopStepStatus,
)
from app.cognitive.loop.steps.prepare_context import PrepareContextStepImpl
from app.cognitive.protocols.tenant_scope import TenantScope


def _ctx() -> LoopContext:
    return LoopContext(
        iteration_id="iter-prep-001",
        tenant_id="t-prep",
        goal_summary="prep test",
    )


def test_execute_returns_succeeded() -> None:
    step = PrepareContextStepImpl()
    result = step.execute(_ctx(), TenantScope(tenant_id="t-prep", user_id="u1"))
    assert result.status == LoopStepStatus.SUCCEEDED
    assert result.step == LoopStepName.PREPARE_CONTEXT


def test_temporal_context_populated() -> None:
    step = PrepareContextStepImpl()
    result = step.execute(_ctx(), TenantScope(tenant_id="t-prep", user_id="u1"))
    tc = result.metadata["temporal_context"]
    assert tc.get("clock_kind") in ("tenant_clock", "unavailable")
    if tc["clock_kind"] == "tenant_clock":
        assert "now_iso" in tc
        assert tc["tsrl_version"] == "phase_6_1_10"


def test_reflection_context_deferred_marker() -> None:
    step = PrepareContextStepImpl()
    result = step.execute(_ctx(), TenantScope(tenant_id="t-prep", user_id="u1"))
    assert result.metadata["reflection_context"] == {}
    assert result.metadata["reflection_context_populator_pending_6_5"] is True


def test_concept_contexts_deferred_to_6_3(monkeypatch) -> None:
    # The conftest autouse stub makes ``is_flag_enabled`` return True for every
    # flag. This test exercises the *concepts-disabled* deferral path; override
    # the stub so ``cognitive_concepts_enabled`` returns False while the other
    # flags remain True (matching the production "concepts off, roles on"
    # rollout intermediate state). Note: prepare_context only writes the four
    # ``*_context_populator_pending_6_3`` markers under that branch; the fifth
    # marker ``tool_context_populator_pending_6_3`` was retired in favour of
    # ``tool_context_populator_pending_6_5`` (Phase 6.5.4) and is no longer
    # asserted.
    def _stub(tenant_id, flag_name, *args, **kwargs):
        if flag_name == "cognitive_concepts_enabled":
            return False
        return True

    monkeypatch.setattr("app.cognitive.feature_flags.is_flag_enabled", _stub)

    step = PrepareContextStepImpl()
    result = step.execute(_ctx(), TenantScope(tenant_id="t-prep", user_id="u1"))
    for key in (
        "identity_context_populator_pending_6_3",
        "project_context_populator_pending_6_3",
        "policy_context_populator_pending_6_3",
        "goal_context_populator_pending_6_3",
    ):
        assert result.metadata[key] is True
