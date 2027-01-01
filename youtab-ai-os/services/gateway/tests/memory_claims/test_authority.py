"""The Simorgh trust-aware activation policy (ADR-0068 §2.15/2.16/5.6)."""

from __future__ import annotations

from datetime import datetime, timezone

from app.memory_claims.authority import (
    Candidate,
    ai_trust_is_lowest,
    can_ai_supersede_higher_trust,
    decide_activation,
)
from app.memory_claims.enums import TrustSource


def _c(fingerprint, trust, polarity="positive", value="Slack", valid_from=None, aid=None):
    return Candidate(
        assertion_id=aid or fingerprint,
        fingerprint=fingerprint,
        trust_source=trust,
        polarity=polarity,
        object_value=value,
        valid_from=valid_from,
    )


def test_no_competitor_activates():
    out = decide_activation(_c("f1", TrustSource.AI_INFERRED.value), None)
    assert out.action == "activate"
    assert out.supersede_target_id is None


def test_duplicate_of_active_is_held():
    cur = _c("same", TrustSource.AI_INFERRED.value)
    new = _c("same", TrustSource.AI_INFERRED.value)
    assert decide_activation(new, cur).action == "hold"


def test_ai_cannot_supersede_higher_trust():
    current = _c("f-user", TrustSource.USER_DECLARED.value, value="Teams", aid="cur")
    new = _c("f-ai", TrustSource.AI_INFERRED.value, value="Slack", aid="new")
    out = decide_activation(new, current)
    assert out.action == "reject"
    assert out.reason == "lower_trust_cannot_supersede"


def test_higher_trust_supersedes_lower():
    current = _c("f-ai", TrustSource.AI_INFERRED.value, value="Slack", aid="cur")
    new = _c("f-user", TrustSource.USER_DECLARED.value, value="Teams", aid="new")
    out = decide_activation(new, current)
    assert out.action == "activate"
    assert out.supersede_target_id == "cur"
    assert out.reason == "higher_trust_supersedes"


def test_equal_trust_conflict_without_valid_time_is_held():
    current = _c("f-a", TrustSource.AI_INFERRED.value, value="Slack", aid="cur")
    new = _c("f-b", TrustSource.AI_INFERRED.value, value="Teams", aid="new")
    out = decide_activation(new, current)
    assert out.action == "hold"
    assert out.reason == "held_equal_trust_conflict"


def test_equal_trust_later_valid_time_supersedes():
    old = datetime(2024, 1, 1, tzinfo=timezone.utc)
    new_t = datetime(2025, 1, 1, tzinfo=timezone.utc)
    current = _c("f-a", TrustSource.AI_INFERRED.value, value="Slack", valid_from=old, aid="cur")
    new = _c("f-b", TrustSource.AI_INFERRED.value, value="Teams", valid_from=new_t, aid="new")
    out = decide_activation(new, current)
    assert out.action == "activate"
    assert out.supersede_target_id == "cur"
    assert out.reason == "later_valid_time_supersedes"


def test_recency_of_insertion_does_not_supersede():
    # Same trust, no valid-time signal: newer insertion must NOT win.
    current = _c("f-a", TrustSource.AI_INFERRED.value, value="Slack", aid="cur")
    new = _c("f-b", TrustSource.AI_INFERRED.value, value="Teams", aid="new")
    assert decide_activation(new, current).supersede_target_id is None


def test_policy_constants():
    assert can_ai_supersede_higher_trust() is False
    assert ai_trust_is_lowest() is True
