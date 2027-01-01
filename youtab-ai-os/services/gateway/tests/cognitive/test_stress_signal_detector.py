"""Phase 6.3.3 — StressSignalDetector tests.

Behavioural-pattern discipline note: tests assert OBSERVATION of
urgency/time-pressure/overload SHAPES in the user message. They
do NOT test for emotional state inference — that would violate
the Phase 6.0.2 anti-pattern guard. All test names + assertions
describe the textual pattern being observed.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from app.cognitive.concepts.detectors import StressSignalDetectorImpl
from app.cognitive.concepts.limits import SignalDetectionMessageTooLarge
from app.cognitive.protocols.tenant_scope import TenantScope


def _scope() -> TenantScope:
    return TenantScope(tenant_id="t-stress", user_id="u-1")


def _detect(message: str):
    detector = StressSignalDetectorImpl()
    with patch("app.db.database.SessionLocal"):
        return detector.detect(message, _scope())


# ---------------------------------------------------------------------------
# 4 patterns covered.
# ---------------------------------------------------------------------------


def test_high_urgency_pattern_from_asap() -> None:
    s = _detect("ship this ASAP, blocking the release")
    assert s is not None
    assert s.pattern == "high_urgency"


def test_high_urgency_pattern_from_stuck() -> None:
    s = _detect("I'm stuck on this PR review")
    assert s is not None
    assert s.pattern == "high_urgency"


def test_time_pressure_pattern_from_deadline() -> None:
    s = _detect("we have a deadline next week for this work")
    assert s is not None
    assert s.pattern == "time_pressure"


def test_time_pressure_pattern_from_by_eod() -> None:
    s = _detect("please finish by EOD")
    assert s is not None
    assert s.pattern == "time_pressure"


def test_overload_pattern_from_long_message() -> None:
    long_message = "describe " + ("X, " * 500) + " all together"
    s = _detect(long_message)
    assert s is not None
    assert s.pattern == "overload"


def test_calm_default_when_no_markers() -> None:
    s = _detect("when you have time, take a look at the design doc")
    assert s is not None
    assert s.pattern == "calm"


# ---------------------------------------------------------------------------
# Signal shape invariants.
# ---------------------------------------------------------------------------


def test_signal_carries_tenant_and_user() -> None:
    s = _detect("ASAP please")
    assert s is not None
    assert s.tenant_id == "t-stress"
    assert s.user_id == "u-1"


def test_signal_confidence_is_bounded() -> None:
    s = _detect("ASAP please")
    assert s is not None
    assert 0.0 <= s.confidence <= 1.0


def test_signal_evidence_refs_empty_in_v1() -> None:
    s = _detect("ASAP please")
    assert s is not None
    assert s.evidence_refs == ()


def test_signal_id_format() -> None:
    s = _detect("ASAP please")
    assert s is not None
    assert s.signal_id.startswith("ss-")


def test_empty_message_returns_none() -> None:
    s = _detect("")
    assert s is None


# ---------------------------------------------------------------------------
# Message-too-large limit.
# ---------------------------------------------------------------------------


def test_message_too_large_raises() -> None:
    detector = StressSignalDetectorImpl()
    huge = "x " * 10000  # ~20000 bytes, exceeds 16384
    with patch("app.db.database.SessionLocal"):
        with pytest.raises(SignalDetectionMessageTooLarge):
            detector.detect(huge, _scope())


# ---------------------------------------------------------------------------
# Default-protocol flag-off short-circuit.
# ---------------------------------------------------------------------------


def test_default_flag_off_returns_none() -> None:
    from app.cognitive.concepts.protocols import DefaultStressSignalDetector

    detector = DefaultStressSignalDetector()
    with patch(
        "app.cognitive.feature_flags.is_flag_enabled",
        return_value=False,
    ):
        s = detector.detect("ASAP please", _scope())
    assert s is None
