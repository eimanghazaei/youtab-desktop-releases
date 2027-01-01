"""Phase 6.1.10 — TSRL property tests.

Tests cover the 7 reserved categories from design doc §25.7:

1. UTC canonical round-trip.
2. Local-context derivation (weekend / business / hour-bucket).
3. DST handling (spring-forward / fall-back).
4. Relative-phrase normalization (operator exemplars).
5. Future-anchor resolution.
6. Missed-expectation detection.
7. Tenancy + calendar-system stubs.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from app.memory.temporal import (
    CONFIDENCE_CERTAIN,
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
    CONFIDENCE_ZERO,
    ExpectationResult,
    ResolvedTemporalIntent,
    TemporalContext,
    TemporalExpectation,
    TemporalInferenceEngine,
    UnsupportedCalendarSystem,
    UserTemporalProfile,
    classify_expectation,
    derive_context,
)


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def _profile(
    tz: str = "America/Los_Angeles",
    user: str = "user_x",
) -> UserTemporalProfile:
    return UserTemporalProfile(
        tenant_id="tenant_a",
        user_id=user,
        iana_timezone=tz,
        locale="en-US",
    )


# ---------------------------------------------------------------------------
# 1 — UTC canonical round-trip.
# ---------------------------------------------------------------------------


def test_derive_context_preserves_utc() -> None:
    """The .utc field equals the input timestamp (after tz normalization)."""
    ts = _utc(2026, 5, 16, 18, 30)
    ctx = derive_context(ts, _profile())
    assert ctx.utc == ts


def test_derive_context_handles_naive_as_utc() -> None:
    """A naive datetime is treated as UTC."""
    naive = datetime(2026, 5, 16, 12, 0)
    ctx = derive_context(naive, _profile())
    assert ctx.utc.tzinfo is not None
    assert ctx.utc == _utc(2026, 5, 16, 12, 0)


# ---------------------------------------------------------------------------
# 2 — Local-context derivation.
# ---------------------------------------------------------------------------


def test_derive_context_local_projection() -> None:
    """UTC 18:30 in LA (PDT, UTC-7 during DST) is 11:30 local."""
    # 2026-05-16 is during DST in California.
    ts = _utc(2026, 5, 16, 18, 30)
    ctx = derive_context(ts, _profile("America/Los_Angeles"))
    assert ctx.local.hour == 11
    assert ctx.local.minute == 30


def test_derive_context_weekend_detection() -> None:
    """2026-05-16 is a Saturday — is_weekend=True."""
    ts = _utc(2026, 5, 16, 18, 0)
    ctx = derive_context(ts, _profile())
    # Saturday = weekday 5.
    assert ctx.weekday_local == 5
    assert ctx.is_weekend is True
    assert ctx.is_business_day is False


def test_derive_context_business_day() -> None:
    """A weekday during work hours → business_day + business_hours."""
    # 2026-05-13 Wednesday at 17:00 UTC = 10:00 PDT.
    ts = _utc(2026, 5, 13, 17, 0)
    ctx = derive_context(ts, _profile())
    assert ctx.is_weekend is False
    assert ctx.is_business_day is True
    assert ctx.is_business_hours is True


def test_derive_context_business_hours_outside_window() -> None:
    """Outside 09:00-18:00 local → not business hours."""
    # 2026-05-13 03:00 UTC = 20:00 PDT (evening, not business).
    ts = _utc(2026, 5, 13, 3, 0)
    ctx = derive_context(ts, _profile())
    assert ctx.is_business_hours is False


def test_derive_context_hour_bucket_morning() -> None:
    """Local 08:00 → morning."""
    # 15:00 UTC = 08:00 PDT.
    ts = _utc(2026, 5, 13, 15, 0)
    ctx = derive_context(ts, _profile())
    assert ctx.hour_bucket == "morning"


def test_derive_context_hour_bucket_afternoon() -> None:
    """Local 14:00 → afternoon."""
    # 21:00 UTC = 14:00 PDT.
    ts = _utc(2026, 5, 13, 21, 0)
    ctx = derive_context(ts, _profile())
    assert ctx.hour_bucket == "afternoon"


def test_derive_context_hour_bucket_night() -> None:
    """Local 23:00 → night."""
    # 06:00 UTC = 23:00 PDT (previous day).
    ts = _utc(2026, 5, 14, 6, 0)
    ctx = derive_context(ts, _profile())
    assert ctx.hour_bucket == "night"


# ---------------------------------------------------------------------------
# 3 — DST handling.
# ---------------------------------------------------------------------------


def test_derive_context_dst_active() -> None:
    """During DST, LA is UTC-7."""
    # 2026-05-16 → PDT.
    ts = _utc(2026, 5, 16, 12, 0)
    ctx = derive_context(ts, _profile("America/Los_Angeles"))
    # 12:00 UTC → 05:00 PDT.
    assert ctx.local.hour == 5


def test_derive_context_dst_inactive() -> None:
    """During standard time (winter), LA is UTC-8."""
    # 2026-01-15 → PST.
    ts = _utc(2026, 1, 15, 12, 0)
    ctx = derive_context(ts, _profile("America/Los_Angeles"))
    # 12:00 UTC → 04:00 PST.
    assert ctx.local.hour == 4


# ---------------------------------------------------------------------------
# 4 — Relative-phrase normalization (operator exemplars).
# ---------------------------------------------------------------------------


def test_resolve_n_days_ago() -> None:
    """'10 days ago' → relative_past, now - 10d."""
    now = _utc(2026, 5, 16, 12, 0)
    intent = TemporalInferenceEngine.resolve("10 days ago", now, _profile())
    assert intent.kind == "relative_past"
    assert intent.confidence == CONFIDENCE_HIGH
    expected = now - timedelta(days=10)
    assert intent.target_datetime == expected


def test_resolve_compound_relative_past() -> None:
    """'10 days and 6 hours ago' → relative_past, now - 10d6h."""
    now = _utc(2026, 5, 16, 12, 0)
    intent = TemporalInferenceEngine.resolve(
        "this should have been done 10 days and 6 hours ago", now, _profile()
    )
    assert intent.kind == "relative_past"
    expected = now - timedelta(days=10, hours=6)
    assert intent.target_datetime == expected


def test_resolve_two_weeks_ago_uses_number_word() -> None:
    """'two weeks ago' resolves via number-word mapping."""
    now = _utc(2026, 5, 16, 12, 0)
    intent = TemporalInferenceEngine.resolve("two weeks ago", now, _profile())
    assert intent.kind == "relative_past"
    assert intent.target_datetime == now - timedelta(weeks=2)


def test_resolve_next_tuesday() -> None:
    """'next Tuesday' resolves to the upcoming Tuesday."""
    # 2026-05-16 is Saturday. Next Tuesday = 2026-05-19.
    now = _utc(2026, 5, 16, 12, 0)
    intent = TemporalInferenceEngine.resolve("next Tuesday", now, _profile())
    assert intent.kind == "relative_future"
    assert intent.target_datetime is not None
    # Project to local + check the day.
    local_target = intent.target_datetime.astimezone(ZoneInfo("America/Los_Angeles"))
    assert local_target.weekday() == 1  # Tuesday


def test_resolve_tomorrow_morning() -> None:
    """'tomorrow morning' → next day at profile work_hours_start (local)."""
    now = _utc(2026, 5, 16, 12, 0)
    intent = TemporalInferenceEngine.resolve("tomorrow morning", now, _profile())
    assert intent.kind == "relative_future"
    local_target = intent.target_datetime.astimezone(ZoneInfo("America/Los_Angeles"))
    # Default work_hours_start=09:00.
    assert local_target.hour == 9


def test_resolve_last_sunday() -> None:
    """'last Sunday' resolves to the previous Sunday."""
    # 2026-05-16 is Saturday. Last Sunday = 2026-05-10.
    now = _utc(2026, 5, 16, 12, 0)
    intent = TemporalInferenceEngine.resolve("last Sunday", now, _profile())
    assert intent.kind == "relative_past"
    local_target = intent.target_datetime.astimezone(ZoneInfo("America/Los_Angeles"))
    assert local_target.weekday() == 6  # Sunday


# ---------------------------------------------------------------------------
# 5 — Future-anchor resolution + confidence semantics.
# ---------------------------------------------------------------------------


def test_resolve_unparseable_returns_zero_confidence() -> None:
    """A garbage phrase → kind=unparseable, confidence=0.0."""
    now = _utc(2026, 5, 16, 12, 0)
    intent = TemporalInferenceEngine.resolve("zfgbq purple banana", now, _profile())
    assert intent.kind == "unparseable"
    assert intent.confidence == CONFIDENCE_ZERO
    assert intent.target_datetime is None


def test_resolve_absolute_iso_format() -> None:
    """ISO-8601 timestamp → kind=absolute, confidence=1.0."""
    intent = TemporalInferenceEngine.resolve(
        "2026-05-20T15:30:00+00:00",
        _utc(2026, 5, 16),
        _profile(),
    )
    assert intent.kind == "absolute"
    assert intent.confidence == CONFIDENCE_CERTAIN
    assert intent.target_datetime == _utc(2026, 5, 20, 15, 30)


def test_resolve_in_three_hours_future() -> None:
    """'in 3 hours' → relative_future, now + 3h."""
    now = _utc(2026, 5, 16, 12, 0)
    intent = TemporalInferenceEngine.resolve("in 3 hours", now, _profile())
    assert intent.kind == "relative_future"
    assert intent.target_datetime == now + timedelta(hours=3)


# ---------------------------------------------------------------------------
# 6 — Missed-expectation detection.
# ---------------------------------------------------------------------------


def test_classify_expectation_on_time() -> None:
    """Within 5-minute tolerance → on_time."""
    expected = _utc(2026, 5, 16, 12, 0)
    observed = _utc(2026, 5, 16, 12, 3)
    result = classify_expectation(
        TemporalExpectation(expected_at=expected, observed_at=observed, profile=_profile())
    )
    assert result.outcome == "on_time"
    assert result.expectation_violated is False


def test_classify_expectation_early() -> None:
    """Observed earlier than expected → early."""
    expected = _utc(2026, 5, 16, 12, 0)
    observed = _utc(2026, 5, 16, 10, 0)
    result = classify_expectation(
        TemporalExpectation(expected_at=expected, observed_at=observed, profile=_profile())
    )
    assert result.outcome == "early"
    assert result.lateness_duration.total_seconds() < 0


def test_classify_expectation_late_minor() -> None:
    """5min < delta < 1h → late_minor."""
    expected = _utc(2026, 5, 16, 12, 0)
    observed = _utc(2026, 5, 16, 12, 30)
    result = classify_expectation(
        TemporalExpectation(expected_at=expected, observed_at=observed, profile=_profile())
    )
    assert result.outcome == "late_minor"
    assert result.expectation_violated is False


def test_classify_expectation_late_major() -> None:
    """1h <= delta < 1d → late_major."""
    expected = _utc(2026, 5, 16, 12, 0)
    observed = _utc(2026, 5, 16, 20, 0)
    result = classify_expectation(
        TemporalExpectation(expected_at=expected, observed_at=observed, profile=_profile())
    )
    assert result.outcome == "late_major"
    assert result.expectation_violated is False


def test_classify_expectation_violated() -> None:
    """delta >= 1d → violated."""
    expected = _utc(2026, 5, 1, 12, 0)
    observed = _utc(2026, 5, 16, 12, 0)
    result = classify_expectation(
        TemporalExpectation(expected_at=expected, observed_at=observed, profile=_profile())
    )
    assert result.outcome == "violated"
    assert result.expectation_violated is True
    assert result.lateness_duration == timedelta(days=15)


# ---------------------------------------------------------------------------
# 7 — Calendar-system stubs + UserTemporalProfile validation.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("calendar", ["jalali", "hijri", "buddhist", "hebrew"])
def test_derive_context_raises_for_non_gregorian_calendar(calendar: str) -> None:
    """v1 anti-scope: non-Gregorian calendars raise UnsupportedCalendarSystem."""
    profile = UserTemporalProfile(
        tenant_id="tenant_a",
        user_id="user_x",
        iana_timezone="UTC",
        calendar_system=calendar,  # type: ignore[arg-type]
    )
    with pytest.raises(UnsupportedCalendarSystem) as exc_info:
        derive_context(_utc(2026, 5, 16), profile)
    assert exc_info.value.calendar_system == calendar


def test_user_temporal_profile_validates_timezone() -> None:
    """Invalid IANA timezone raises at profile-construction time."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        UserTemporalProfile(
            tenant_id="tenant_a",
            iana_timezone="Not/A_Real_Zone",
        )


def test_user_temporal_profile_default_weekend_is_sat_sun() -> None:
    """Operator §25.4 default: weekend = Sat + Sun."""
    profile = UserTemporalProfile(tenant_id="t", iana_timezone="UTC")
    assert profile.weekend_days == (5, 6)


def test_user_temporal_profile_custom_weekend_days() -> None:
    """Cultures with Fri-Sat weekends (Middle East) override."""
    profile = UserTemporalProfile(
        tenant_id="t",
        iana_timezone="Asia/Tehran",
        weekend_days=(4, 5),  # Friday + Saturday
    )
    assert profile.weekend_days == (4, 5)


def test_user_temporal_profile_default_calendar_is_gregorian() -> None:
    profile = UserTemporalProfile(tenant_id="t", iana_timezone="UTC")
    assert profile.calendar_system == "gregorian"


def test_user_temporal_profile_carries_tenant_id() -> None:
    """Tenancy invariant: every profile binds to a tenant."""
    profile = UserTemporalProfile(
        tenant_id="tenant_xyz",
        user_id="user_abc",
        iana_timezone="Europe/Amsterdam",
    )
    assert profile.tenant_id == "tenant_xyz"
    assert profile.user_id == "user_abc"


# ---------------------------------------------------------------------------
# 8 — Multi-clock projection.
# ---------------------------------------------------------------------------


def test_temporal_context_to_utc_returns_utc() -> None:
    ctx = derive_context(_utc(2026, 5, 16, 12, 0), _profile())
    assert ctx.to_utc() == _utc(2026, 5, 16, 12, 0)


def test_temporal_context_to_local_returns_local() -> None:
    ctx = derive_context(_utc(2026, 5, 16, 12, 0), _profile())
    assert ctx.to_local() == ctx.local


def test_temporal_context_to_business_clock_returns_local_during_business_hours() -> None:
    # 17:00 UTC = 10:00 PDT on a Wednesday.
    ctx = derive_context(_utc(2026, 5, 13, 17, 0), _profile())
    assert ctx.to_business_clock() is not None
    assert ctx.to_business_clock() == ctx.local


def test_temporal_context_to_business_clock_returns_none_outside_hours() -> None:
    # 03:00 UTC = 20:00 PDT (after hours).
    ctx = derive_context(_utc(2026, 5, 13, 3, 0), _profile())
    assert ctx.to_business_clock() is None


# ---------------------------------------------------------------------------
# 9 — Pure-function discipline (no DB / Redis / filesystem).
# ---------------------------------------------------------------------------


def test_temporal_module_does_not_import_sqlalchemy() -> None:
    """The TSRL module is pure — no DB imports allowed."""
    import inspect

    from app.memory import temporal

    source = inspect.getsource(temporal)
    forbidden = ("sqlalchemy", "SessionLocal", "redis", "Redis")
    for token in forbidden:
        assert token not in source, (
            f"TSRL module must not import {token!r} — " f"operator §25.4 pure-function invariant"
        )


def test_temporal_module_no_DB_writes_string_in_source() -> None:
    """No reference to memory_temporal table writes in TSRL — operator
    §25.4 "no DB writes from TSRL itself"."""
    import inspect

    from app.memory import temporal

    source = inspect.getsource(temporal)
    forbidden_table_refs = (
        "insert_temporal",
        "memory_temporal.",
        "db.add(",
        "db.commit(",
    )
    for token in forbidden_table_refs:
        assert (
            token not in source
        ), f"TSRL module must not reference {token!r} — pure-function discipline"
