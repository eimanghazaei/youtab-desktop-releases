"""The deterministic eligibility gate: pure, bounded, no Engine (ADR-0068 §5.3)."""

from __future__ import annotations

from app.memory_claims.config import limits
from app.memory_claims.eligibility import assertion_trust_source, evaluate_eligibility
from app.memory_claims.enums import TrustSource

LIMITS = limits()


def _eval(**overrides):
    base = dict(
        source_kind="episodic",
        source_origin="user",
        content="The user prefers dark mode and works in the Berlin office.",
        limits=LIMITS,
        policy_generation=1,
    )
    base.update(overrides)
    return evaluate_eligibility(**base)


def test_eligible_user_episodic_text():
    d = _eval()
    assert d.eligible is True
    assert d.reason == "eligible"
    assert d.policy_generation == 1


def test_short_content_is_not_eligible():
    assert _eval(content="hi").eligible is False


def test_ai_origin_is_not_independent_evidence():
    d = _eval(source_origin="agent")
    assert d.eligible is False
    assert d.reason == "ai_origin_not_independent"


def test_non_text_content_is_not_eligible():
    assert _eval(content="1234567890 !!!! ==== 999999 ------").eligible is False


def test_ineligible_kind():
    assert _eval(source_kind="short_term").eligible is False


def test_extracted_trust_is_always_ai_inferred():
    # Regardless of the source origin, an extracted assertion is AI-inferred and
    # can never outrank human/verified material.
    assert assertion_trust_source("user") is TrustSource.AI_INFERRED
    assert assertion_trust_source("observation") is TrustSource.AI_INFERRED
