"""Phase 6.3.5 — PrepareContextStepImpl x Phase 6.3 concept substrate integration."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

from app.cognitive.concepts.models import (
    DecisionPattern,
    Goal,
    GoalProvenance,
    GoalStatus,
    TrustScore,
)
from app.cognitive.loop.models import LoopContext, LoopStepStatus
from app.cognitive.loop.steps.prepare_context import PrepareContextStepImpl
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope(tenant: str = "t-prep", user: str = "u-1") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _ctx(
    *,
    iteration_id: str = "iter-1",
    goal_context: dict | None = None,
) -> LoopContext:
    return LoopContext(
        iteration_id=iteration_id,
        tenant_id="t-prep",
        goal_summary="ship the feature",
        goal_context=goal_context or {},
    )


# ---------------------------------------------------------------------------
# Flag-OFF — all 5 concept slots stay empty + pending markers preserved.
# ---------------------------------------------------------------------------


def test_flag_off_keeps_concept_slots_empty() -> None:
    step = PrepareContextStepImpl()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        result = step.execute(_ctx(), _scope())
    assert result.status == LoopStepStatus.SUCCEEDED
    m = result.metadata
    assert m["concepts_enabled"] is False
    assert m["identity_context"] == {}
    assert m["project_context"] == {}
    assert m["policy_context"] == {}
    # goal_context preserves ctx.goal_context (which is empty here).
    assert m["goal_context"] == {}
    # Pending markers preserved when concepts flag off.
    assert m.get("identity_context_populator_pending_6_3") is True
    assert m.get("project_context_populator_pending_6_3") is True
    assert m.get("policy_context_populator_pending_6_3") is True
    assert m.get("goal_context_populator_pending_6_3") is True


def test_flag_off_preserves_goal_context_threaded_keys() -> None:
    """6.4-threaded keys (step_results / plan / act_result) survive
    flag-off prepare_context."""
    step = PrepareContextStepImpl()
    pre_threaded = {
        "step_results": [{"step": "reason", "status": "succeeded"}],
        "plan": {"plan_id": "p-1"},
        "act_result": {"succeeded": True},
        "observed_outcome": {"succeeded": True},
    }
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        result = step.execute(_ctx(goal_context=pre_threaded), _scope())
    gc = result.metadata["goal_context"]
    assert gc["step_results"] == pre_threaded["step_results"]
    assert gc["plan"] == pre_threaded["plan"]
    assert gc["act_result"] == pre_threaded["act_result"]


# ---------------------------------------------------------------------------
# Flag-ON — concept substrate populates 5 slots.
# ---------------------------------------------------------------------------


def _canned_trust_score(action_class: str, score: float) -> TrustScore:
    return TrustScore(
        tenant_id="t-prep",
        user_id="u-1",
        action_class=action_class,
        score=score,
        sample_size=5,
        last_updated_at=datetime.now(timezone.utc),
    )


def _canned_decision_pattern(dimension: str, value: str) -> DecisionPattern:
    return DecisionPattern(
        pattern_id=f"dp-{dimension}",
        tenant_id="t-prep",
        user_id="u-1",
        dimension=dimension,
        value=value,
        confidence=0.6,
        sample_size=10,
        last_updated_at=datetime.now(timezone.utc),
    )


def _canned_goal(
    *,
    goal_id: str,
    statement: str,
    project_id: str | None = None,
) -> Goal:
    return Goal(
        goal_id=goal_id,
        tenant_id="t-prep",
        user_id="u-1",
        statement=statement,
        status=GoalStatus.ACTIVE,
        provenance=GoalProvenance.USER_ASSERTED,
        priority=70,
        declared_at=datetime.now(timezone.utc),
        last_touched_at=datetime.now(timezone.utc),
        metadata={"project_id": project_id} if project_id else {},
    )


def test_flag_on_identity_context_populated() -> None:
    step = PrepareContextStepImpl()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        with (
            patch(
                "app.cognitive.concepts.protocols.DefaultTrustScoreReader.all_for_user",
                return_value=[
                    _canned_trust_score("code_edit", 0.8),
                    _canned_trust_score("outbound_message", 0.6),
                ],
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultDecisionPatternMiner.patterns_for",
                return_value=[
                    _canned_decision_pattern("presentation_style", "terse_preferred"),
                ],
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultGoalStackReader.current_goals",
                return_value=[],
            ),
        ):
            result = step.execute(_ctx(), _scope())
    identity = result.metadata["identity_context"]
    assert identity["user_id"] == "u-1"
    assert len(identity["trust_scores"]) == 2
    assert identity["trust_scores"][0]["action_class"] == "code_edit"
    assert identity["trust_scores"][0]["score"] == 0.8
    assert len(identity["decision_patterns"]) == 1
    assert identity["decision_patterns"][0]["dimension"] == "presentation_style"


def test_flag_on_goal_context_adds_active_goals() -> None:
    step = PrepareContextStepImpl()
    goals = [
        _canned_goal(goal_id="g-1", statement="ship X"),
        _canned_goal(goal_id="g-2", statement="ship Y"),
    ]
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        with (
            patch(
                "app.cognitive.concepts.protocols.DefaultGoalStackReader.current_goals",
                return_value=goals,
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultTrustScoreReader.all_for_user",
                return_value=[],
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultDecisionPatternMiner.patterns_for",
                return_value=[],
            ),
        ):
            result = step.execute(_ctx(), _scope())
    gc = result.metadata["goal_context"]
    assert "active_goals" in gc
    assert len(gc["active_goals"]) == 2
    assert {g["goal_id"] for g in gc["active_goals"]} == {"g-1", "g-2"}


def test_flag_on_goal_context_preserves_6_4_threaded_keys() -> None:
    """6.4-threaded keys (step_results / plan / act_result) survive
    the active_goals addition."""
    step = PrepareContextStepImpl()
    pre_threaded = {
        "step_results": [{"step": "reason", "status": "succeeded"}],
        "plan": {"plan_id": "p-1"},
        "act_result": {"succeeded": True},
    }
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        with (
            patch(
                "app.cognitive.concepts.protocols.DefaultGoalStackReader.current_goals",
                return_value=[],
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultTrustScoreReader.all_for_user",
                return_value=[],
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultDecisionPatternMiner.patterns_for",
                return_value=[],
            ),
        ):
            result = step.execute(_ctx(goal_context=pre_threaded), _scope())
    gc = result.metadata["goal_context"]
    assert gc["step_results"] == pre_threaded["step_results"]
    assert gc["plan"] == pre_threaded["plan"]
    assert gc["act_result"] == pre_threaded["act_result"]
    assert "active_goals" in gc  # Added without overwriting


def test_flag_on_project_context_filters_goals_by_project_id() -> None:
    step = PrepareContextStepImpl()
    goals = [
        _canned_goal(goal_id="g-x", statement="task in proj X", project_id="proj-x"),
        _canned_goal(goal_id="g-y", statement="task in proj Y", project_id="proj-y"),
        _canned_goal(goal_id="g-none", statement="task with no project"),
    ]
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        with (
            patch(
                "app.cognitive.concepts.protocols.DefaultGoalStackReader.current_goals",
                return_value=goals,
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultTrustScoreReader.all_for_user",
                return_value=[],
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultDecisionPatternMiner.patterns_for",
                return_value=[],
            ),
        ):
            result = step.execute(
                _ctx(goal_context={"project_id": "proj-x"}),
                _scope(),
            )
    proj = result.metadata["project_context"]
    assert proj["project_id"] == "proj-x"
    in_proj = proj["active_goals_in_project"]
    assert len(in_proj) == 1
    assert in_proj[0]["goal_id"] == "g-x"


def test_flag_on_policy_context_marks_phase_6_5_deferrals() -> None:
    step = PrepareContextStepImpl()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        with (
            patch(
                "app.cognitive.concepts.protocols.DefaultGoalStackReader.current_goals",
                return_value=[],
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultTrustScoreReader.all_for_user",
                return_value=[],
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultDecisionPatternMiner.patterns_for",
                return_value=[],
            ),
        ):
            result = step.execute(_ctx(), _scope())
    policy = result.metadata["policy_context"]
    assert policy["tenant_id"] == "t-prep"
    assert policy["sovereignty_preference_populator_pending_6_5"] is True
    assert policy["safety_strict_populator_pending_6_5"] is True


def test_tool_context_pending_6_5_marker() -> None:
    """tool_context is empty + flagged populator_pending_6_5 (Phase 6.5
    multi-agent roles owns the canonical tool registry)."""
    step = PrepareContextStepImpl()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        result = step.execute(_ctx(), _scope())
    assert result.metadata["tool_context"] == {}
    assert result.metadata.get("tool_context_populator_pending_6_5") is True


# ---------------------------------------------------------------------------
# Temporal context still works alongside concepts.
# ---------------------------------------------------------------------------


def test_temporal_context_populated_regardless_of_concepts_flag() -> None:
    """TSRL temporal context populates whether or not concepts flag is on."""
    step = PrepareContextStepImpl()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        result = step.execute(_ctx(), _scope())
    tc = result.metadata["temporal_context"]
    assert tc.get("clock_kind") in ("tenant_clock", "unavailable")


# ---------------------------------------------------------------------------
# Output summary integrates concept counts.
# ---------------------------------------------------------------------------


def test_output_summary_includes_concept_counts() -> None:
    step = PrepareContextStepImpl()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=True,
    ):
        with (
            patch(
                "app.cognitive.concepts.protocols.DefaultGoalStackReader.current_goals",
                return_value=[_canned_goal(goal_id="g-1", statement="task")],
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultTrustScoreReader.all_for_user",
                return_value=[_canned_trust_score("code_edit", 0.7)],
            ),
            patch(
                "app.cognitive.concepts.protocols.DefaultDecisionPatternMiner.patterns_for",
                return_value=[],
            ),
        ):
            result = step.execute(_ctx(), _scope())
    s = result.output_summary
    assert "concepts_enabled=True" in s
    assert "trust_scores=1" in s
    assert "active_goals=1" in s
