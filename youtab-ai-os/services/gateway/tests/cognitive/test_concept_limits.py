"""Phase 6.3.1 — property tests for app.cognitive.concepts.limits."""

from __future__ import annotations

import importlib

import pytest

from app.cognitive.concepts import limits


def test_max_active_goals_per_user_default() -> None:
    assert limits.MAX_ACTIVE_GOALS_PER_USER == 50


def test_max_goal_lineage_depth_matches_memory_lineage_depth() -> None:
    from app.memory.limits import MAX_LINEAGE_DEPTH

    assert limits.MAX_GOAL_LINEAGE_DEPTH == MAX_LINEAGE_DEPTH == 8


def test_max_decision_pattern_mining_horizon_days_default() -> None:
    assert limits.MAX_DECISION_PATTERN_MINING_HORIZON_DAYS == 30


def test_max_signal_detection_message_bytes_default() -> None:
    assert limits.MAX_SIGNAL_DETECTION_MESSAGE_BYTES == 16384


# ---------------------------------------------------------------------------
# Env-var override.
# ---------------------------------------------------------------------------


def test_env_var_overrides_compiled_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONCEPT_MAX_ACTIVE_GOALS_PER_USER", "200")
    reloaded = importlib.reload(limits)
    try:
        assert reloaded.MAX_ACTIVE_GOALS_PER_USER == 200
    finally:
        monkeypatch.delenv("CONCEPT_MAX_ACTIVE_GOALS_PER_USER", raising=False)
        importlib.reload(limits)


def test_invalid_env_value_falls_back_silently(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONCEPT_MAX_GOAL_LINEAGE_DEPTH", "not-a-number")
    reloaded = importlib.reload(limits)
    try:
        assert reloaded.MAX_GOAL_LINEAGE_DEPTH == 8
    finally:
        monkeypatch.delenv("CONCEPT_MAX_GOAL_LINEAGE_DEPTH", raising=False)
        importlib.reload(limits)


# ---------------------------------------------------------------------------
# Exception hierarchy.
# ---------------------------------------------------------------------------


_EXPECTED_EXCEPTIONS: tuple[str, ...] = (
    "ConceptLimitExceeded",
    "ActiveGoalsLimitExceeded",
    "GoalLineageDepthExceeded",
    "DecisionPatternMiningHorizonExceeded",
    "SignalDetectionMessageTooLarge",
)


@pytest.mark.parametrize("name", _EXPECTED_EXCEPTIONS)
def test_exception_class_exists(name: str) -> None:
    assert hasattr(limits, name)


@pytest.mark.parametrize("name", _EXPECTED_EXCEPTIONS[1:])
def test_exception_inherits_from_base(name: str) -> None:
    cls = getattr(limits, name)
    assert issubclass(cls, limits.ConceptLimitExceeded)


def test_base_exception_has_error_code_and_http_status() -> None:
    assert limits.ConceptLimitExceeded.error_code == "concept_limit_exceeded"
    assert limits.ConceptLimitExceeded.http_status == 413
