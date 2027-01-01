"""Phase 6.3.3 — IntentSignalDetector tests."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from app.cognitive.concepts.detectors import IntentSignalDetectorImpl
from app.cognitive.concepts.limits import SignalDetectionMessageTooLarge
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope() -> TenantScope:
    return TenantScope(tenant_id="t-intent", user_id="u-1")


def _detect(message: str):
    detector = IntentSignalDetectorImpl()
    with patch("app.db.database.SessionLocal"):
        return detector.detect(message, _scope())


# ---------------------------------------------------------------------------
# Each of the 7 intent shapes triggers on a representative phrase.
# ---------------------------------------------------------------------------


def test_quick_lookup_shape() -> None:
    s = _detect("what is the auth flow?")
    assert s is not None
    assert s.shape == "quick_lookup"


def test_deep_investigation_shape() -> None:
    s = _detect("can you trace why this endpoint returns 500?")
    assert s is not None
    assert s.shape == "deep_investigation"


def test_emergency_fix_shape() -> None:
    s = _detect("production is broken, fix now")
    assert s is not None
    assert s.shape == "emergency_fix"


def test_refactor_shape() -> None:
    s = _detect("please refactor this module into smaller pieces")
    assert s is not None
    assert s.shape == "refactor"


def test_strategic_decision_shape() -> None:
    s = _detect("should we use Redis or PostgreSQL for this?")
    assert s is not None
    assert s.shape == "strategic_decision"


def test_exploration_shape() -> None:
    s = _detect("tell me about how the cognitive loop works")
    assert s is not None
    assert s.shape == "exploration"


def test_maintenance_shape() -> None:
    s = _detect("bump the requests library dependency")
    assert s is not None
    assert s.shape == "maintenance"


# ---------------------------------------------------------------------------
# No-match returns None.
# ---------------------------------------------------------------------------


def test_no_match_returns_none() -> None:
    s = _detect("xyzzy plover plugh")  # nothing in the patterns
    assert s is None


def test_empty_message_returns_none() -> None:
    s = _detect("")
    assert s is None


# ---------------------------------------------------------------------------
# Signal shape invariants.
# ---------------------------------------------------------------------------


def test_signal_carries_tenant_and_user() -> None:
    s = _detect("what is OAuth?")
    assert s is not None
    assert s.tenant_id == "t-intent"
    assert s.user_id == "u-1"


def test_signal_confidence_is_bounded() -> None:
    s = _detect("what is the time?")
    assert s is not None
    assert 0.0 <= s.confidence <= 1.0


def test_signal_evidence_refs_empty_in_v1() -> None:
    """Phase 6.5 will populate evidence_refs with memory_id pointers."""
    s = _detect("what is the time?")
    assert s is not None
    assert s.evidence_refs == ()


def test_signal_id_format() -> None:
    s = _detect("what is the time?")
    assert s is not None
    assert s.signal_id.startswith("is-")


# ---------------------------------------------------------------------------
# Message-too-large limit.
# ---------------------------------------------------------------------------


def test_message_too_large_raises() -> None:
    detector = IntentSignalDetectorImpl()
    huge = "x " * 10000  # ~20000 bytes, exceeds 16384
    with patch("app.db.database.SessionLocal"):
        with pytest.raises(SignalDetectionMessageTooLarge):
            detector.detect(huge, _scope())


# ---------------------------------------------------------------------------
# Default-protocol flag-off short-circuit.
# ---------------------------------------------------------------------------


def test_default_flag_off_returns_none() -> None:
    from app.cognitive.concepts.protocols import DefaultIntentSignalDetector

    detector = DefaultIntentSignalDetector()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        s = detector.detect("what is the time?", _scope())
    assert s is None
