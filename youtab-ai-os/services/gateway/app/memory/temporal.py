"""Phase 6.1.10 — Temporal Semantic Reasoning Layer (TSRL).

The lightweight pure-function reasoning layer reserved at Commit
6.1.3.1 (PHASE_06_1_DESIGN.md §25). Operator-locked at 2026-05-16.

**Doctrine: "store little, derive much."** This module persists
nothing. Callers pass an :class:`UserTemporalProfile` + a timestamp /
phrase / expectation; the pure functions return derived shapes. No
DB writes, no recall-pipeline coupling, no out-of-process cache. Optional short-
lived caching is the caller's discipline.

**Composition (does not replace):**

* the memory_temporal table's ``event_at`` column (Phase 6.1.1 storage) stays canonical UTC.
* ``TemporalMemoryShape`` (Phase 6.1.2) stays the author-facing input.
* ``CausalEventMemoryPayload`` (Phase 6.1.3) stays the event-causality
  overlay.

This module reads from those forms; it never writes to them. A
future capability commit (likely Phase 6.4 cognitive loop or Phase
6.7 approval workflow) wires TSRL into recall scoring + missed-
expectation alerts.

**Five capabilities (operator-locked 2026-05-16, design doc §25.2):**

1. Resolve absolute time (UTC + timezone + DST).
2. Derive local context (weekday / business / hour bucket).
3. Resolve relative human time ("10 days ago", "next Tuesday", ...).
4. Detect missed expectations ("should have been done two weeks ago").
5. Support future anchors ("next week Tuesday this should happen").

**Five architectural components (§25.3):**

* :class:`UserTemporalProfile` — per-user temporal config.
* :class:`TemporalContext` — derived context from timestamp + profile.
* :class:`TemporalInferenceEngine` — phrase + now + profile → intent.
* :class:`TemporalExpectation` — deadline + lateness classification.
* Multi-clock methods on :class:`TemporalContext` (UTC / local /
  business / human-relative / event-relative).

**Calendar systems v1:** Gregorian fully implemented. Jalali / Hijri
/ Buddhist / Hebrew are accepted in :class:`UserTemporalProfile` but
raise :class:`UnsupportedCalendarSystem` at derivation time — leaving
the seam open for a future capability commit that vendors the
relevant calendar libraries.

**No third-party dependencies.** Python stdlib ``zoneinfo`` only.
"""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta, timezone
from typing import Final, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# Type aliases + canonical constants.
# ---------------------------------------------------------------------------


CalendarSystem = Literal[
    "gregorian",
    "jalali",
    "hijri",
    "buddhist",
    "hebrew",
]


HourBucket = Literal["night", "morning", "afternoon", "evening"]


IntentKind = Literal[
    "absolute",
    "relative_past",
    "relative_future",
    "anchor",
    "unparseable",
]


ExpectationOutcome = Literal[
    "early",
    "on_time",
    "late_minor",
    "late_major",
    "violated",
]


# Hand-tunable hour-bucket boundaries (local time).
_HOUR_BUCKETS: Final[tuple[tuple[int, int, HourBucket], ...]] = (
    (5, 12, "morning"),
    (12, 17, "afternoon"),
    (17, 22, "evening"),
    # night wraps; handled as default below
)


# Number-word mapping for relative phrases ("two weeks ago").
_NUMBER_WORDS: Final[dict[str, int]] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "a": 1,
    "an": 1,
    "half": 0,
}


# Weekday name → index (Mon=0 .. Sun=6).
_WEEKDAY_INDEX: Final[dict[str, int]] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


# Discrete confidence buckets (operator Q6 — discrete, not continuous).
CONFIDENCE_CERTAIN: Final[float] = 1.0
CONFIDENCE_HIGH: Final[float] = 0.8
CONFIDENCE_MEDIUM: Final[float] = 0.6
CONFIDENCE_ZERO: Final[float] = 0.0


# Missed-expectation thresholds (tunable later).
_TOLERANCE_ON_TIME = timedelta(minutes=5)
_TOLERANCE_LATE_MINOR = timedelta(hours=1)
_TOLERANCE_LATE_MAJOR = timedelta(days=1)


# ---------------------------------------------------------------------------
# Exceptions.
# ---------------------------------------------------------------------------


class TemporalReasoningError(Exception):
    """Base for every TSRL error."""

    error_code: str = "temporal_reasoning_error"


class UnsupportedCalendarSystem(TemporalReasoningError):
    """Raised when a non-Gregorian calendar system is requested but
    not yet implemented.

    Per operator §25 anti-scope (2026-05-16): v1 ships Gregorian only.
    Jalali / Hijri / Buddhist / Hebrew profiles are accepted at the
    profile-shape layer (so persistence + downstream phases can carry
    the field) but derivation raises this exception — leaving the
    seam open for a future capability commit that vendors the
    relevant calendar libraries.
    """

    error_code: str = "temporal_unsupported_calendar_system"

    def __init__(self, calendar_system: str) -> None:
        super().__init__(
            f"calendar system {calendar_system!r} not yet supported "
            f"(v1 ships Gregorian only; future capability commit "
            f"reserved for additional systems)"
        )
        self.calendar_system = calendar_system


class InvalidTimezone(TemporalReasoningError):
    """Raised when :class:`UserTemporalProfile.iana_timezone` is not a
    recognized IANA zone name."""

    error_code: str = "temporal_invalid_timezone"


# ---------------------------------------------------------------------------
# UserTemporalProfile.
# ---------------------------------------------------------------------------


class UserTemporalProfile(BaseModel):
    """Per-user temporal configuration.

    **Tenancy carries through** — every TSRL function takes a profile,
    so cross-tenant temporal reasoning is the caller's discipline
    (TSRL doesn't fetch/store profiles itself; the caller provides).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str | None = Field(None, max_length=64)
    iana_timezone: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="IANA timezone name (e.g. 'America/Los_Angeles', 'Europe/Amsterdam', 'Asia/Tehran').",
    )
    locale: str = Field(
        "en-US",
        max_length=16,
        description="BCP 47 locale code (e.g. 'en-US', 'fa-IR', 'nl-NL').",
    )
    work_hours_start: time = Field(default=time(9, 0))
    work_hours_end: time = Field(default=time(18, 0))
    weekend_days: tuple[int, ...] = Field(
        default=(5, 6),
        description="Mon=0 .. Sun=6. Default (5, 6) = Saturday + Sunday.",
    )
    calendar_system: CalendarSystem = Field(default="gregorian")

    @field_validator("iana_timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
            raise ValueError(f"invalid IANA timezone: {value!r}") from exc
        return value

    @field_validator("weekend_days")
    @classmethod
    def _validate_weekend_days(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        for day in value:
            if not 0 <= day <= 6:
                raise ValueError(f"weekend_days must be in [0, 6] (Mon=0 .. Sun=6); got {day}")
        return value


# ---------------------------------------------------------------------------
# TemporalContext (derived).
# ---------------------------------------------------------------------------


class TemporalContext(BaseModel):
    """Derived semantic context for a single (timestamp, profile) pair.

    Multi-clock view (operator §25.3 #5):
    * ``utc`` — UTC instant (tz-aware).
    * ``local`` — instant projected into the profile timezone.
    * ``hour_bucket`` — coarse local-time bucket for human reasoning.
    * ``is_business_hours`` — local time within profile work-hours
      window AND it's a business day.

    The shape is pure data — no methods that touch the DB.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    utc: datetime
    local: datetime
    weekday_local: int = Field(..., ge=0, le=6)
    is_weekend: bool
    is_business_day: bool
    is_business_hours: bool
    hour_bucket: HourBucket
    local_iso: str

    def to_utc(self) -> datetime:
        """Project to UTC clock."""
        return self.utc

    def to_local(self) -> datetime:
        """Project to local clock."""
        return self.local

    def to_business_clock(self) -> datetime | None:
        """Project to the business clock — returns the local datetime
        only when ``is_business_hours``; ``None`` otherwise."""
        return self.local if self.is_business_hours else None


# ---------------------------------------------------------------------------
# ResolvedTemporalIntent + TemporalInferenceEngine.
# ---------------------------------------------------------------------------


class ResolvedTemporalIntent(BaseModel):
    """Output of :meth:`TemporalInferenceEngine.resolve`.

    ``target_datetime`` is ``None`` only when ``kind == "unparseable"``.
    ``confidence`` uses the discrete bucket set (per operator Q6):
    1.0 / 0.8 / 0.6 / 0.0.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_datetime: datetime | None
    confidence: float = Field(..., ge=0.0, le=1.0)
    kind: IntentKind
    evidence: str = Field(
        default="", description="The phrase fragment that matched, or empty for unparseable."
    )


# Compiled regex patterns — module-level so they amortize across resolve calls.
_RE_RELATIVE_PAST_COMPOUND = re.compile(
    r"(?P<n1>\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a|an)"
    r"\s+"
    r"(?P<u1>days?|weeks?|months?|hours?|minutes?|years?)"
    r"(?:\s+and\s+"
    r"(?P<n2>\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a|an)"
    r"\s+"
    r"(?P<u2>days?|weeks?|months?|hours?|minutes?|years?)"
    r")?"
    r"\s+ago",
    re.IGNORECASE,
)


_RE_RELATIVE_FUTURE = re.compile(
    r"(?:in\s+)?"
    r"(?P<n1>\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a|an)"
    r"\s+"
    r"(?P<u1>days?|weeks?|months?|hours?|minutes?|years?)"
    r"(?:\s+from\s+now)?",
    re.IGNORECASE,
)


_RE_NEXT_LAST_WEEKDAY = re.compile(
    r"\b(?P<dir>next|last|this)\s+"
    r"(?P<wd>monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)


_RE_TOMORROW_YESTERDAY = re.compile(
    r"\b(?P<word>tomorrow|yesterday|today)" r"(?:\s+(?P<period>morning|afternoon|evening|night))?",
    re.IGNORECASE,
)


def _parse_number(token: str) -> int:
    """Convert a number token to int, supporting digits + number-words."""
    token = token.strip().lower()
    if token.isdigit():
        return int(token)
    return _NUMBER_WORDS.get(token, 0)


def _unit_to_timedelta(n: int, unit: str) -> timedelta:
    """Convert (count, unit) to timedelta. Months/years are
    approximated (30 days / 365 days)."""
    unit = unit.lower().rstrip("s")
    if unit == "day":
        return timedelta(days=n)
    if unit == "week":
        return timedelta(weeks=n)
    if unit == "hour":
        return timedelta(hours=n)
    if unit == "minute":
        return timedelta(minutes=n)
    if unit == "month":
        return timedelta(days=30 * n)
    if unit == "year":
        return timedelta(days=365 * n)
    return timedelta(0)


class TemporalInferenceEngine:
    """Phrase + now + profile → :class:`ResolvedTemporalIntent`.

    Hand-tuned rule set per operator §25.2 directive. LLM-assisted
    parsing is a Phase 6.x or 7.x follow-up if accuracy is operationally
    insufficient.
    """

    @classmethod
    def resolve(
        cls,
        phrase: str,
        now: datetime,
        profile: UserTemporalProfile,
    ) -> ResolvedTemporalIntent:
        """Resolve a temporal phrase to a normalized intent.

        Both ``now`` and the returned ``target_datetime`` are UTC.
        Anchors against the profile timezone are projected back to
        UTC before return.
        """
        if not phrase or not phrase.strip():
            return ResolvedTemporalIntent(
                target_datetime=None,
                confidence=CONFIDENCE_ZERO,
                kind="unparseable",
                evidence="",
            )

        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        # 1. Absolute ISO-8601 parse first (most precise).
        intent = cls._try_absolute(phrase)
        if intent is not None:
            return intent

        # 2. Tomorrow / yesterday / today.
        intent = cls._try_relative_anchor(phrase, now, profile)
        if intent is not None:
            return intent

        # 3. Next / last / this <weekday>.
        intent = cls._try_weekday_anchor(phrase, now, profile)
        if intent is not None:
            return intent

        # 4. "N units ago" (relative past, possibly compound).
        intent = cls._try_relative_past(phrase, now)
        if intent is not None:
            return intent

        # 5. "in N units" (relative future).
        intent = cls._try_relative_future(phrase, now)
        if intent is not None:
            return intent

        return ResolvedTemporalIntent(
            target_datetime=None,
            confidence=CONFIDENCE_ZERO,
            kind="unparseable",
            evidence="",
        )

    @staticmethod
    def _try_absolute(phrase: str) -> ResolvedTemporalIntent | None:
        try:
            parsed = datetime.fromisoformat(phrase.strip())
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return ResolvedTemporalIntent(
            target_datetime=parsed,
            confidence=CONFIDENCE_CERTAIN,
            kind="absolute",
            evidence=phrase.strip(),
        )

    @staticmethod
    def _try_relative_anchor(
        phrase: str,
        now: datetime,
        profile: UserTemporalProfile,
    ) -> ResolvedTemporalIntent | None:
        match = _RE_TOMORROW_YESTERDAY.search(phrase)
        if not match:
            return None
        word = match.group("word").lower()
        period = (match.group("period") or "").lower()

        tz = ZoneInfo(profile.iana_timezone)
        local_now = now.astimezone(tz)
        if word == "tomorrow":
            anchor_local = local_now + timedelta(days=1)
            kind: IntentKind = "relative_future"
        elif word == "yesterday":
            anchor_local = local_now - timedelta(days=1)
            kind = "relative_past"
        else:  # today
            anchor_local = local_now
            kind = "anchor"

        # Apply period-of-day adjustment.
        if period == "morning":
            anchor_local = anchor_local.replace(
                hour=profile.work_hours_start.hour,
                minute=profile.work_hours_start.minute,
                second=0,
                microsecond=0,
            )
        elif period == "afternoon":
            anchor_local = anchor_local.replace(hour=14, minute=0, second=0, microsecond=0)
        elif period == "evening":
            anchor_local = anchor_local.replace(hour=19, minute=0, second=0, microsecond=0)
        elif period == "night":
            anchor_local = anchor_local.replace(hour=22, minute=0, second=0, microsecond=0)

        target_utc = anchor_local.astimezone(timezone.utc)
        return ResolvedTemporalIntent(
            target_datetime=target_utc,
            confidence=CONFIDENCE_CERTAIN if not period else CONFIDENCE_HIGH,
            kind=kind,
            evidence=match.group(0),
        )

    @staticmethod
    def _try_weekday_anchor(
        phrase: str,
        now: datetime,
        profile: UserTemporalProfile,
    ) -> ResolvedTemporalIntent | None:
        match = _RE_NEXT_LAST_WEEKDAY.search(phrase)
        if not match:
            return None
        direction = match.group("dir").lower()
        target_weekday = _WEEKDAY_INDEX[match.group("wd").lower()]

        tz = ZoneInfo(profile.iana_timezone)
        local_now = now.astimezone(tz)
        current_weekday = local_now.weekday()
        delta_days = target_weekday - current_weekday

        if direction == "next":
            # "next Tuesday" — strictly future. If today is Tuesday,
            # this is ambiguous (could mean today or +7 days). Default
            # to +7 days with medium confidence.
            if delta_days <= 0:
                delta_days += 7
                confidence = (
                    CONFIDENCE_MEDIUM if (target_weekday == current_weekday) else CONFIDENCE_HIGH
                )
            else:
                confidence = CONFIDENCE_HIGH
            kind: IntentKind = "relative_future"
        elif direction == "last":
            if delta_days >= 0:
                delta_days -= 7
            confidence = CONFIDENCE_HIGH
            kind = "relative_past"
        else:  # this
            if delta_days < 0:
                delta_days += 7
            confidence = CONFIDENCE_HIGH if delta_days != 0 else CONFIDENCE_MEDIUM
            kind = "anchor"

        target_local = local_now + timedelta(days=delta_days)
        target_utc = target_local.astimezone(timezone.utc)
        return ResolvedTemporalIntent(
            target_datetime=target_utc,
            confidence=confidence,
            kind=kind,
            evidence=match.group(0),
        )

    @staticmethod
    def _try_relative_past(
        phrase: str,
        now: datetime,
    ) -> ResolvedTemporalIntent | None:
        # Find the "ago" anchor; everything before is the count expression.
        if "ago" not in phrase.lower():
            return None
        match = _RE_RELATIVE_PAST_COMPOUND.search(phrase)
        if not match:
            return None

        n1 = _parse_number(match.group("n1"))
        u1 = match.group("u1")
        delta = _unit_to_timedelta(n1, u1)

        if match.group("n2") and match.group("u2"):
            n2 = _parse_number(match.group("n2"))
            delta += _unit_to_timedelta(n2, match.group("u2"))

        target = now - delta
        return ResolvedTemporalIntent(
            target_datetime=target,
            confidence=CONFIDENCE_HIGH,
            kind="relative_past",
            evidence=match.group(0),
        )

    @staticmethod
    def _try_relative_future(
        phrase: str,
        now: datetime,
    ) -> ResolvedTemporalIntent | None:
        # Look for "in N units" (or "N units from now").
        if not (
            re.search(
                r"\bin\s+\d|\bfrom now\b|\bin\s+(?:one|two|three|four|five|six|seven|eight|nine|ten)",
                phrase,
                re.IGNORECASE,
            )
        ):
            return None
        match = _RE_RELATIVE_FUTURE.search(phrase)
        if not match:
            return None
        n1 = _parse_number(match.group("n1"))
        delta = _unit_to_timedelta(n1, match.group("u1"))
        target = now + delta
        return ResolvedTemporalIntent(
            target_datetime=target,
            confidence=CONFIDENCE_HIGH,
            kind="relative_future",
            evidence=match.group(0),
        )


# ---------------------------------------------------------------------------
# derive_context — pure function.
# ---------------------------------------------------------------------------


def _hour_bucket(local_hour: int) -> HourBucket:
    for start, end, bucket in _HOUR_BUCKETS:
        if start <= local_hour < end:
            return bucket
    # 22-04 wraps; default to night
    return "night"


def derive_context(
    timestamp: datetime,
    profile: UserTemporalProfile,
) -> TemporalContext:
    """Return the derived :class:`TemporalContext` for ``timestamp``
    under ``profile``.

    ``timestamp`` may be UTC or any tz-aware datetime; naive timestamps
    are treated as UTC. The function is PURE — no DB, no network, no
    filesystem.

    Raises :class:`UnsupportedCalendarSystem` if the profile requests
    a non-Gregorian calendar (v1 anti-scope per operator §25.4).
    """
    if profile.calendar_system != "gregorian":
        raise UnsupportedCalendarSystem(profile.calendar_system)

    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    utc_ts = timestamp.astimezone(timezone.utc)

    try:
        tz = ZoneInfo(profile.iana_timezone)
    except ZoneInfoNotFoundError as exc:
        raise InvalidTimezone(profile.iana_timezone) from exc
    local_ts = utc_ts.astimezone(tz)
    weekday = local_ts.weekday()
    is_weekend = weekday in set(profile.weekend_days)
    is_business_day = not is_weekend
    local_time_only = local_ts.time()
    is_business_hours = (
        is_business_day and profile.work_hours_start <= local_time_only < profile.work_hours_end
    )

    return TemporalContext(
        utc=utc_ts,
        local=local_ts,
        weekday_local=weekday,
        is_weekend=is_weekend,
        is_business_day=is_business_day,
        is_business_hours=is_business_hours,
        hour_bucket=_hour_bucket(local_ts.hour),
        local_iso=local_ts.isoformat(),
    )


# ---------------------------------------------------------------------------
# TemporalExpectation + classify.
# ---------------------------------------------------------------------------


class TemporalExpectation(BaseModel):
    """Input shape for :func:`classify_expectation`.

    Captures (expected_at, observed_at) + profile context for
    lateness classification.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    expected_at: datetime
    observed_at: datetime
    profile: UserTemporalProfile


class ExpectationResult(BaseModel):
    """Output of :func:`classify_expectation`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: ExpectationOutcome
    lateness_duration: timedelta = Field(
        ...,
        description="Negative if observation is EARLIER than expected (early).",
    )
    expectation_violated: bool


def classify_expectation(
    expectation: TemporalExpectation,
) -> ExpectationResult:
    """Classify a (expected, observed) pair into one of 5 buckets.

    Tolerance bands (hand-tunable):
    * ``|delta| < 5min``        → ``on_time``
    * ``delta <= -5min``        → ``early``
    * ``5min <= delta < 1h``    → ``late_minor``
    * ``1h <= delta < 1d``      → ``late_major``
    * ``delta >= 1d``           → ``violated`` (expectation breached)
    """
    expected = expectation.expected_at
    observed = expectation.observed_at
    if expected.tzinfo is None:
        expected = expected.replace(tzinfo=timezone.utc)
    if observed.tzinfo is None:
        observed = observed.replace(tzinfo=timezone.utc)

    delta = observed - expected
    abs_delta = abs(delta)

    if delta < -_TOLERANCE_ON_TIME:
        outcome: ExpectationOutcome = "early"
    elif abs_delta <= _TOLERANCE_ON_TIME:
        outcome = "on_time"
    elif delta < _TOLERANCE_LATE_MINOR:
        outcome = "late_minor"
    elif delta < _TOLERANCE_LATE_MAJOR:
        outcome = "late_major"
    else:
        outcome = "violated"

    return ExpectationResult(
        outcome=outcome,
        lateness_duration=delta,
        expectation_violated=(outcome == "violated"),
    )


__all__ = [
    "CONFIDENCE_CERTAIN",
    "CONFIDENCE_HIGH",
    "CONFIDENCE_MEDIUM",
    "CONFIDENCE_ZERO",
    "CalendarSystem",
    "ExpectationOutcome",
    "ExpectationResult",
    "HourBucket",
    "IntentKind",
    "InvalidTimezone",
    "ResolvedTemporalIntent",
    "TemporalContext",
    "TemporalExpectation",
    "TemporalInferenceEngine",
    "TemporalReasoningError",
    "UnsupportedCalendarSystem",
    "UserTemporalProfile",
    "classify_expectation",
    "derive_context",
]
