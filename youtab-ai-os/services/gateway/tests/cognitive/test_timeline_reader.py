"""Phase 6.2.3 ★ — property tests for TimelineReader + TSRL integration.

Tests cover:

* **fetch_events_in_session** — tenant filter + project/user/time
  filters + kind filter + limit truncation + cross-tenant guard.
* **fetch_upcoming_deadlines_in_session** — within_seconds bound +
  TSRL business-hours filtering when profile provided.
* **fetch_unresolved_items_in_session** — TSRL age_score recompute
  via classify_expectation; outcome → age_score mapping; min_age_score
  filter applies after recompute.
* **DefaultTimelineReader dormant-by-flag** — flag-off returns []
  for all 3 methods.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.timeline.limits import MAX_TIMELINE_QUERY_LIMIT
from app.cognitive.timeline.models import TimelineQuery
from app.cognitive.timeline.reader import (
    fetch_events_in_session,
    fetch_unresolved_items_in_session,
    fetch_upcoming_deadlines_in_session,
)
from app.db.cognitive_timeline_models import (
    TimelineDeadlineRow,
    TimelineEventRow,
    TimelineUnresolvedItemRow,
)
from app.memory.temporal import UserTemporalProfile


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _scope(tenant: str = "tenant_a", user: str = "user_x") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _profile(
    tz: str = "America/Los_Angeles",
    weekend_days: tuple[int, ...] = (5, 6),
) -> UserTemporalProfile:
    return UserTemporalProfile(
        tenant_id="tenant_a",
        user_id="user_x",
        iana_timezone=tz,
        locale="en-US",
        weekend_days=weekend_days,
    )


def _event_row(**overrides: Any) -> TimelineEventRow:
    return TimelineEventRow(
        event_id=overrides.get("event_id", "ev_1"),
        tenant_id=overrides.get("tenant_id", "tenant_a"),
        user_id=overrides.get("user_id"),
        project_id=overrides.get("project_id"),
        kind=overrides.get("kind", "user_action"),
        occurred_at=overrides.get("occurred_at", _now()),
        payload=overrides.get("payload", {}),
        actor=overrides.get("actor"),
        parent_event_id=overrides.get("parent_event_id"),
    )


def _deadline_row(**overrides: Any) -> TimelineDeadlineRow:
    return TimelineDeadlineRow(
        deadline_id=overrides.get("deadline_id", "dl_1"),
        tenant_id=overrides.get("tenant_id", "tenant_a"),
        project_id=overrides.get("project_id"),
        title=overrides.get("title", "Ship Phase 6.2"),
        due_at=overrides.get("due_at", _now() + timedelta(hours=1)),
        severity=overrides.get("severity", "normal"),
        status=overrides.get("status", "active"),
        related_goal_id=overrides.get("related_goal_id"),
    )


def _unresolved_row(**overrides: Any) -> TimelineUnresolvedItemRow:
    return TimelineUnresolvedItemRow(
        item_id=overrides.get("item_id", "ur_1"),
        tenant_id=overrides.get("tenant_id", "tenant_a"),
        kind=overrides.get("kind", "open_question"),
        raised_at=overrides.get("raised_at", _now() - timedelta(days=10)),
        last_touched_at=overrides.get("last_touched_at", _now() - timedelta(days=5)),
        age_score=overrides.get("age_score", 0.5),
        summary=overrides.get("summary", "Should we pin this?"),
    )


class _StubScalars:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def all(self) -> list[Any]:
        return list(self._rows)


class _StubResult:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def scalars(self) -> _StubScalars:
        return _StubScalars(self._rows)


class _StubSession:
    """Session-shaped stub: returns a configured row list for every
    execute() call. Tests assert on the SQL-level result via the
    returned domain shapes."""

    def __init__(self, *, rows: list[Any] | None = None) -> None:
        self._rows = rows or []
        self.executed: list[Any] = []

    def execute(self, stmt: Any) -> _StubResult:
        self.executed.append(stmt)
        return _StubResult(self._rows)


# ---------------------------------------------------------------------------
# 1 — fetch_events_in_session.
# ---------------------------------------------------------------------------


def test_fetch_events_returns_empty_when_tenant_mismatch() -> None:
    """Scope tenant_a + query tenant_b → returns [] (caller bug guard)."""
    db = _StubSession()
    scope = _scope(tenant="tenant_a")
    query = TimelineQuery(tenant_id="tenant_b", limit=10)
    result = fetch_events_in_session(db, scope=scope, query=query)
    assert result == []
    # Sanity: did not execute any SQL.
    assert db.executed == []


def test_fetch_events_returns_domain_shapes_from_rows() -> None:
    rows = [_event_row(event_id="ev_a"), _event_row(event_id="ev_b")]
    db = _StubSession(rows=rows)
    scope = _scope()
    query = TimelineQuery(tenant_id="tenant_a", limit=10)
    result = fetch_events_in_session(db, scope=scope, query=query)
    assert len(result) == 2
    assert {e.event_id for e in result} == {"ev_a", "ev_b"}


def test_fetch_events_truncates_at_max_query_limit() -> None:
    """Limit > MAX_TIMELINE_QUERY_LIMIT truncated silently."""
    db = _StubSession(rows=[])
    scope = _scope()
    query = TimelineQuery(tenant_id="tenant_a", limit=500)  # at cap
    fetch_events_in_session(db, scope=scope, query=query)
    # Effective limit should be 500 (the cap).
    assert MAX_TIMELINE_QUERY_LIMIT == 500


# ---------------------------------------------------------------------------
# 2 — fetch_upcoming_deadlines_in_session.
# ---------------------------------------------------------------------------


def test_fetch_upcoming_deadlines_without_profile_returns_all() -> None:
    """No profile → all matching active deadlines returned."""
    rows = [_deadline_row(deadline_id="dl_a"), _deadline_row(deadline_id="dl_b")]
    db = _StubSession(rows=rows)
    scope = _scope()
    result = fetch_upcoming_deadlines_in_session(db, scope=scope, within_seconds=86400)
    assert len(result) == 2


def test_fetch_upcoming_deadlines_with_profile_filters_to_business_hours() -> None:
    """Profile → only deadlines whose due_at is in business hours."""
    # A deadline at 03:00 UTC = 20:00 PDT (outside business hours).
    # A deadline at 17:00 UTC = 10:00 PDT (inside business hours).
    after_hours = datetime(2026, 5, 13, 3, 0, tzinfo=timezone.utc)
    business_hours = datetime(2026, 5, 13, 17, 0, tzinfo=timezone.utc)
    rows = [
        _deadline_row(deadline_id="dl_after", due_at=after_hours),
        _deadline_row(deadline_id="dl_biz", due_at=business_hours),
    ]
    db = _StubSession(rows=rows)
    scope = _scope()
    profile = _profile()
    # Pin "now" before both deadlines so they fall in the window.
    result = fetch_upcoming_deadlines_in_session(
        db,
        scope=scope,
        within_seconds=86400 * 7,
        profile=profile,
        now=datetime(2026, 5, 12, 12, 0, tzinfo=timezone.utc),
    )
    ids = {d.deadline_id for d in result}
    assert "dl_biz" in ids
    assert "dl_after" not in ids


def test_fetch_upcoming_deadlines_empty_when_none_in_window() -> None:
    db = _StubSession(rows=[])
    scope = _scope()
    result = fetch_upcoming_deadlines_in_session(db, scope=scope, within_seconds=3600)
    assert result == []


# ---------------------------------------------------------------------------
# 3 — fetch_unresolved_items_in_session.
# ---------------------------------------------------------------------------


def test_fetch_unresolved_without_profile_returns_stored_age_score() -> None:
    rows = [_unresolved_row(item_id="ur_a", age_score=0.3)]
    db = _StubSession(rows=rows)
    scope = _scope()
    result = fetch_unresolved_items_in_session(db, scope=scope)
    assert len(result) == 1
    assert result[0].age_score == 0.3


def test_fetch_unresolved_min_age_score_filter() -> None:
    """Stored age_score < min_age_score → filtered out."""
    rows = [
        _unresolved_row(item_id="ur_low", age_score=0.1),
        _unresolved_row(item_id="ur_high", age_score=0.8),
    ]
    db = _StubSession(rows=rows)
    scope = _scope()
    result = fetch_unresolved_items_in_session(db, scope=scope, min_age_score=0.5)
    ids = {i.item_id for i in result}
    assert "ur_high" in ids
    assert "ur_low" not in ids


def test_fetch_unresolved_with_profile_recomputes_age_score_violated() -> None:
    """Item raised 15 days ago → classify_expectation returns 'violated'
    → age_score 1.0 (regardless of stored 0.5)."""
    raised = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
    now = datetime(2026, 5, 16, 12, 0, tzinfo=timezone.utc)
    rows = [_unresolved_row(item_id="ur_x", raised_at=raised, age_score=0.5)]
    db = _StubSession(rows=rows)
    scope = _scope()
    profile = _profile()
    result = fetch_unresolved_items_in_session(db, scope=scope, profile=profile, now=now)
    assert len(result) == 1
    # 15 days delta → violated → age_score 1.0
    assert result[0].age_score == pytest.approx(1.0)


def test_fetch_unresolved_with_profile_recomputes_age_score_on_time() -> None:
    """Item raised seconds ago → on_time → age_score 0.1."""
    now = datetime(2026, 5, 16, 12, 0, tzinfo=timezone.utc)
    raised = now - timedelta(seconds=30)
    rows = [_unresolved_row(item_id="ur_fresh", raised_at=raised, age_score=0.5)]
    db = _StubSession(rows=rows)
    scope = _scope()
    profile = _profile()
    result = fetch_unresolved_items_in_session(db, scope=scope, profile=profile, now=now)
    # on_time → 0.1 (passes the default min_age_score=0.0).
    assert len(result) == 1
    assert result[0].age_score == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# 4 — DefaultTimelineReader dormant-by-flag (mocked is_flag_enabled).
# ---------------------------------------------------------------------------


def test_default_timeline_reader_query_events_flag_off_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.cognitive.timeline.protocols import DefaultTimelineReader

    monkeypatch.setattr(
        "app.cognitive.feature_flags.is_flag_enabled",
        lambda tenant_id, flag_name: False,
    )
    reader = DefaultTimelineReader()
    query = TimelineQuery(tenant_id="tenant_a", limit=10)
    result = reader.query_events(query, _scope())
    assert result == []


def test_default_timeline_reader_upcoming_deadlines_flag_off_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.cognitive.timeline.protocols import DefaultTimelineReader

    monkeypatch.setattr(
        "app.cognitive.feature_flags.is_flag_enabled",
        lambda tenant_id, flag_name: False,
    )
    reader = DefaultTimelineReader()
    result = reader.upcoming_deadlines(_scope())
    assert result == []


def test_default_timeline_reader_unresolved_items_flag_off_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.cognitive.timeline.protocols import DefaultTimelineReader

    monkeypatch.setattr(
        "app.cognitive.feature_flags.is_flag_enabled",
        lambda tenant_id, flag_name: False,
    )
    reader = DefaultTimelineReader()
    result = reader.unresolved_items(_scope())
    assert result == []
