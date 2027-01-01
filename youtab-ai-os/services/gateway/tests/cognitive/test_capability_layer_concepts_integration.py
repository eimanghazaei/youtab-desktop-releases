"""Phase 6.3.6 — capability-layer integration matrix for Human Concept Understanding.

Per PHASE_06_3_DESIGN.md section 11.1 + ADR 0011. Exercises all 6
capability layers' concept-consumption patterns through the
adapter. Tests are mock-driven — they assert that the adapter
routes capability-layer requests to the correct Default* method.

Mirrors the Phase 6.2.5 + 6.4.6 capability-layer integration
matrix discipline.

| Capability layer | Concept consumption tested |
|---|---|
| Chatbot system | detect_intent + detect_stress for response shaping |
| Multi-agent orchestration | current_goals drives role assignment |
| Autonomous agent | declare_goal + link_to_deadline goal-decomposition |
| Workflow automation | update_goal_status on workflow steps |
| IDE copilot | patterns_for shapes diff-suggestion verbosity |
| Code intelligence | all_trust_scores_for_user weights diff acceptance |
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from app.cognitive.concepts import adapter
from app.cognitive.concepts.models import (
    DecisionPattern,
    Goal,
    GoalProvenance,
    GoalStatus,
    IntentSignal,
    StressSignal,
    TrustScore,
)
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope(tenant: str = "tenant_a", user: str = "user_x") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _canned_goal(goal_id: str = "g-1") -> Goal:
    now = _now()
    return Goal(
        goal_id=goal_id,
        tenant_id="tenant_a",
        user_id="user_x",
        statement="ship the feature",
        status=GoalStatus.ACTIVE,
        provenance=GoalProvenance.USER_ASSERTED,
        priority=70,
        declared_at=now,
        last_touched_at=now,
    )


def _canned_intent() -> IntentSignal:
    return IntentSignal(
        signal_id="is-1",
        tenant_id="tenant_a",
        user_id="user_x",
        shape="quick_lookup",
        confidence=0.7,
        detected_at=_now(),
    )


def _canned_stress() -> StressSignal:
    return StressSignal(
        signal_id="ss-1",
        tenant_id="tenant_a",
        user_id="user_x",
        pattern="high_urgency",
        confidence=0.7,
        detected_at=_now(),
    )


def _canned_trust(action_class: str = "code_edit") -> TrustScore:
    return TrustScore(
        tenant_id="tenant_a",
        user_id="user_x",
        action_class=action_class,
        score=0.8,
        sample_size=10,
        last_updated_at=_now(),
    )


def _canned_pattern(dimension: str = "presentation_style") -> DecisionPattern:
    return DecisionPattern(
        pattern_id=f"dp-{dimension}",
        tenant_id="tenant_a",
        user_id="user_x",
        dimension=dimension,
        value="terse_preferred",
        confidence=0.6,
        sample_size=15,
        last_updated_at=_now(),
    )


# ---------------------------------------------------------------------------
# 1. Chatbot system — detect_intent + detect_stress for response shaping.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chatbot_detects_intent_and_stress_on_message() -> None:
    with (
        patch("app.cognitive.concepts.adapter._intent_detector") as mock_intent,
        patch("app.cognitive.concepts.adapter._stress_detector") as mock_stress,
    ):
        mock_intent.return_value.detect.return_value = _canned_intent()
        mock_stress.return_value.detect.return_value = _canned_stress()
        intent = await adapter.detect_intent(message="what is OAuth ASAP?", scope=_scope())
        stress = await adapter.detect_stress(message="what is OAuth ASAP?", scope=_scope())
    assert intent is not None
    assert intent.shape == "quick_lookup"
    assert stress is not None
    assert stress.pattern == "high_urgency"


# ---------------------------------------------------------------------------
# 2. Multi-agent orchestration — current_goals drives role assignment.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_agent_reads_current_goals() -> None:
    with patch("app.cognitive.concepts.adapter._goal_reader") as mock_reader:
        mock_reader.return_value.current_goals.return_value = [
            _canned_goal("g-1"),
            _canned_goal("g-2"),
        ]
        goals = await adapter.current_goals(scope=_scope(), user_id="user_x")
    assert len(goals) == 2
    mock_reader.return_value.current_goals.assert_called_once()


# ---------------------------------------------------------------------------
# 3. Autonomous agent — declare_goal + link_to_deadline.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_autonomous_agent_declares_goal_and_links_deadline() -> None:
    with patch("app.cognitive.concepts.adapter._goal_writer") as mock_writer:
        await adapter.declare_goal(goal=_canned_goal(), scope=_scope())
        await adapter.link_goal_to_deadline(goal_id="g-1", deadline_id="d-99", scope=_scope())
    mock_writer.return_value.declare_goal.assert_called_once()
    mock_writer.return_value.link_to_deadline.assert_called_once_with("g-1", "d-99", _scope())


# ---------------------------------------------------------------------------
# 4. Workflow automation — update_goal_status on workflow steps.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workflow_updates_goal_status_on_each_step() -> None:
    with patch("app.cognitive.concepts.adapter._goal_writer") as mock_writer:
        for new_status in ("active", "blocked", "completed"):
            await adapter.update_goal_status(goal_id="g-1", status=new_status, scope=_scope())
    assert mock_writer.return_value.update_status.call_count == 3
    last_call = mock_writer.return_value.update_status.call_args
    assert last_call.args == ("g-1", "completed", _scope())


# ---------------------------------------------------------------------------
# 5. IDE copilot — patterns_for shapes diff-suggestion verbosity.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ide_copilot_reads_decision_patterns_for_verbosity() -> None:
    with patch("app.cognitive.concepts.adapter._pattern_miner") as mock_miner:
        mock_miner.return_value.patterns_for.return_value = [
            _canned_pattern("presentation_style"),
            _canned_pattern("review_thoroughness"),
        ]
        patterns = await adapter.patterns_for(user_id="user_x", scope=_scope())
    assert len(patterns) == 2
    assert {p.dimension for p in patterns} == {
        "presentation_style",
        "review_thoroughness",
    }


# ---------------------------------------------------------------------------
# 6. Code intelligence — all_trust_scores_for_user weights diff acceptance.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_code_intelligence_reads_all_trust_scores() -> None:
    with patch("app.cognitive.concepts.adapter._trust_reader") as mock_reader:
        mock_reader.return_value.all_for_user.return_value = [
            _canned_trust("code_edit"),
            _canned_trust("outbound_message"),
        ]
        scores = await adapter.all_trust_scores_for_user(user_id="user_x", scope=_scope())
    assert len(scores) == 2
    assert {s.action_class for s in scores} == {
        "code_edit",
        "outbound_message",
    }


# ---------------------------------------------------------------------------
# Get-single-trust-score + refresh path.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_trust_score_routes_to_reader() -> None:
    with patch("app.cognitive.concepts.adapter._trust_reader") as mock_reader:
        mock_reader.return_value.get.return_value = _canned_trust()
        score = await adapter.get_trust_score(
            user_id="user_x",
            action_class="code_edit",
            scope=_scope(),
        )
    assert score is not None
    assert score.score == 0.8


@pytest.mark.asyncio
async def test_refresh_patterns_routes_with_since_days() -> None:
    with patch("app.cognitive.concepts.adapter._pattern_miner") as mock_miner:
        mock_miner.return_value.refresh.return_value = [
            _canned_pattern(),
        ]
        result = await adapter.refresh_patterns(user_id="user_x", scope=_scope(), since_days=15)
    mock_miner.return_value.refresh.assert_called_once_with("user_x", _scope(), since_days=15)
    assert len(result) == 1


@pytest.mark.asyncio
async def test_get_goal_routes_to_reader() -> None:
    with patch("app.cognitive.concepts.adapter._goal_reader") as mock_reader:
        mock_reader.return_value.get_goal.return_value = _canned_goal()
        goal = await adapter.get_goal(goal_id="g-1", scope=_scope())
    assert goal is not None
    assert goal.goal_id == "g-1"


@pytest.mark.asyncio
async def test_goal_lineage_routes_to_reader() -> None:
    with patch("app.cognitive.concepts.adapter._goal_reader") as mock_reader:
        mock_reader.return_value.goal_lineage.return_value = [
            _canned_goal("child"),
            _canned_goal("parent"),
        ]
        chain = await adapter.goal_lineage(goal_id="child", scope=_scope())
    assert len(chain) == 2


# ---------------------------------------------------------------------------
# Adapter surface inventory — anti-shrink.
# ---------------------------------------------------------------------------


def test_adapter_exports_12_entry_points() -> None:
    """Adapter MUST export exactly these 12 public functions.
    Adding more is fine; removing requires a paired
    PHASE_06_3_DESIGN.md scope-reduction note."""
    expected = {
        "current_goals",
        "get_goal",
        "goal_lineage",
        "declare_goal",
        "update_goal_status",
        "link_goal_to_deadline",
        "detect_intent",
        "detect_stress",
        "get_trust_score",
        "all_trust_scores_for_user",
        "patterns_for",
        "refresh_patterns",
    }
    assert expected.issubset(set(adapter.__all__))


def test_adapter_does_not_eagerly_import_protocols() -> None:
    """The lazy _<protocol>() accessor pattern preserves the import
    graph discipline established by Phase 6.2.5 + 6.4.6 adapters."""
    import inspect

    source = inspect.getsource(adapter)
    # Module-level imports must not pull in protocols.
    top_level_lines = []
    in_function = False
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith(("def ", "async def ")):
            in_function = True
            continue
        if in_function and not line.startswith(" ") and stripped:
            in_function = False
        if not in_function:
            top_level_lines.append(line)
    top_level = "\n".join(top_level_lines)
    assert (
        "from app.cognitive.concepts.protocols import Default" not in top_level
    ), "adapter must lazy-import Default* classes via _<protocol>() helpers"
