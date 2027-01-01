"""Tests for ``app.cognitive.concepts``."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.cognitive.concepts import (
    DecisionPattern,
    DecisionPatternMiner,
    Goal,
    GoalStackReader,
    GoalStackWriter,
    GoalStatus,
    IntentSignal,
    IntentSignalDetector,
    StressSignal,
    StressSignalDetector,
    TrustScore,
    TrustScoreReader,
)
from app.cognitive.concepts.models import GoalProvenance
from app.cognitive.concepts.protocols import (
    DefaultDecisionPatternMiner,
    DefaultGoalStackReader,
    DefaultGoalStackWriter,
    DefaultIntentSignalDetector,
    DefaultStressSignalDetector,
    DefaultTrustScoreReader,
)
from app.cognitive.contracts_test_helpers import assert_protocol_conforms


# ---------------------------------------------------------------------------
# Protocol conformance.
# ---------------------------------------------------------------------------


def test_goal_stack_reader_conforms():
    assert_protocol_conforms(DefaultGoalStackReader(), GoalStackReader)


def test_goal_stack_writer_conforms():
    assert_protocol_conforms(DefaultGoalStackWriter(), GoalStackWriter)


def test_intent_signal_detector_conforms():
    assert_protocol_conforms(DefaultIntentSignalDetector(), IntentSignalDetector)


def test_stress_signal_detector_conforms():
    assert_protocol_conforms(DefaultStressSignalDetector(), StressSignalDetector)


def test_trust_score_reader_conforms():
    assert_protocol_conforms(DefaultTrustScoreReader(), TrustScoreReader)


def test_decision_pattern_miner_conforms():
    assert_protocol_conforms(DefaultDecisionPatternMiner(), DecisionPatternMiner)


# ---------------------------------------------------------------------------
# Shape validation.
# ---------------------------------------------------------------------------


def test_goal_provenance_distinguished():
    """User-asserted vs inferred MUST be a typed distinction so UI
    can label inferences."""
    user_goal = Goal(
        goal_id="g_1",
        tenant_id="tenant_a",
        statement="Ship Phase 6.0",
        status=GoalStatus.ACTIVE,
        provenance=GoalProvenance.USER_ASSERTED,
        declared_at=datetime.now(timezone.utc),
        last_touched_at=datetime.now(timezone.utc),
    )
    inferred_goal = Goal(
        goal_id="g_2",
        tenant_id="tenant_a",
        statement="Avoid PLC scope creep",
        status=GoalStatus.ACTIVE,
        provenance=GoalProvenance.INFERRED,
        declared_at=datetime.now(timezone.utc),
        last_touched_at=datetime.now(timezone.utc),
    )
    assert user_goal.provenance != inferred_goal.provenance


def test_trust_score_clamped():
    with pytest.raises(Exception):
        TrustScore(
            tenant_id="t",
            user_id="u",
            action_class="code_edit",
            score=1.5,  # > 1.0 — must reject
            last_updated_at=datetime.now(timezone.utc),
        )


def test_stress_signal_is_pattern_not_emotion():
    """Anti-pattern guard: StressSignal carries a behavioural pattern
    string, not an emotion claim. Test asserts the shape."""
    sig = StressSignal(
        signal_id="s_1",
        tenant_id="t",
        pattern="high_urgency",
        detected_at=datetime.now(timezone.utc),
    )
    assert (
        sig.pattern
        in {
            "high_urgency",
            "overload",
            "time_pressure",
            "calm",
        }
        or len(sig.pattern) <= 32
    )
