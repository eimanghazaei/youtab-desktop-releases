"""Phase 6.2.2 ★ — property tests for DefaultTimelineWriter.

Tests cover:

* **Flag-off behaviour** — dormant-by-flag rollout means flag-off
  results in no DB writes, no audits, no raises (silent no-op).
* **Writer helper paths** — each of the 3 session-bound helpers
  writes 1 row + 1 audit row with the correct audit kind.
* **Cross-tenant rejection (OWASP A01)** — assert_event_tenant_match
  rejects mismatched tenants for ALL 3 helpers BEFORE any db.add().
* **Audit row carries correct payload** — kind / target_id /
  details inspection.

No live DB required — uses the recording-Session stub pattern from
6.1.4 onwards.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.timeline.errors import CrossTenantTimelineRejected
from app.cognitive.timeline.models import (
    TimelineDeadline,
    TimelineEvent,
    TimelineEventKind,
    TimelineUnresolvedItem,
)
from app.cognitive.timeline.writer import (
    assert_event_tenant_match,
    insert_deadline_in_session,
    insert_event_in_session,
    insert_unresolved_in_session,
)


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _scope(tenant: str = "tenant_a", user: str = "user_x") -> TenantScope:
    return TenantScope(tenant_id=tenant, user_id=user)


def _event(tenant: str = "tenant_a", **overrides: Any) -> TimelineEvent:
    return TimelineEvent(
        event_id=overrides.get("event_id", "ev_1"),
        tenant_id=tenant,
        user_id=overrides.get("user_id"),
        project_id=overrides.get("project_id"),
        kind=overrides.get("kind", TimelineEventKind.USER_ACTION),
        occurred_at=overrides.get("occurred_at", _now()),
        payload=overrides.get("payload", {}),
        actor=overrides.get("actor"),
        parent_event_id=overrides.get("parent_event_id"),
    )


def _deadline(tenant: str = "tenant_a", **overrides: Any) -> TimelineDeadline:
    return TimelineDeadline(
        deadline_id=overrides.get("deadline_id", "dl_1"),
        tenant_id=tenant,
        project_id=overrides.get("project_id"),
        title=overrides.get("title", "Ship Phase 6.2"),
        due_at=overrides.get("due_at", _now()),
        severity=overrides.get("severity", "normal"),
        status=overrides.get("status", "active"),
        related_goal_id=overrides.get("related_goal_id"),
    )


def _unresolved(tenant: str = "tenant_a", **overrides: Any) -> TimelineUnresolvedItem:
    return TimelineUnresolvedItem(
        item_id=overrides.get("item_id", "ur_1"),
        tenant_id=tenant,
        kind=overrides.get("kind", "open_question"),
        raised_at=overrides.get("raised_at", _now()),
        last_touched_at=overrides.get("last_touched_at", _now()),
        age_score=overrides.get("age_score", 0.5),
        summary=overrides.get("summary", "Should we pin this?"),
    )


class _RecordingSession:
    """Session-shaped stub: records every add() + commit() call."""

    def __init__(self) -> None:
        self.added: list[Any] = []
        self.commits = 0

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    def commit(self) -> None:
        self.commits += 1


# ---------------------------------------------------------------------------
# 1 — assert_event_tenant_match.
# ---------------------------------------------------------------------------


def test_assert_event_tenant_match_passes_when_equal() -> None:
    """Same tenant → no raise."""
    assert_event_tenant_match("tenant_a", "tenant_a")


def test_assert_event_tenant_match_raises_when_mismatch() -> None:
    """Different tenant → CrossTenantTimelineRejected with both sides."""
    with pytest.raises(CrossTenantTimelineRejected) as exc_info:
        assert_event_tenant_match("tenant_a", "tenant_b")
    err = exc_info.value
    assert err.scope_tenant == "tenant_a"
    assert err.row_tenant == "tenant_b"


# ---------------------------------------------------------------------------
# 2 — insert_event_in_session (append).
# ---------------------------------------------------------------------------


def test_insert_event_writes_one_row_plus_one_audit() -> None:
    db = _RecordingSession()
    scope = _scope()
    event = _event(tenant="tenant_a")
    insert_event_in_session(db, scope=scope, event=event)
    # 1 timeline_event row + 1 audit row.
    assert len(db.added) == 2
    audit = db.added[-1]
    assert audit.action == "cognitive_timeline_event_appended"
    assert audit.target_kind == "timeline_event"
    assert audit.target_id == "ev_1"
    assert audit.details["event_id"] == "ev_1"
    assert audit.details["kind"] == "user_action"


def test_insert_event_cross_tenant_rejected_before_add() -> None:
    """Scope tenant_a + event tenant_b → rejected before any db.add()."""
    db = _RecordingSession()
    scope = _scope(tenant="tenant_a")
    event = _event(tenant="tenant_b")
    with pytest.raises(CrossTenantTimelineRejected):
        insert_event_in_session(db, scope=scope, event=event)
    assert db.added == []


def test_insert_event_preserves_parent_event_id() -> None:
    db = _RecordingSession()
    scope = _scope()
    event = _event(parent_event_id="ev_parent")
    insert_event_in_session(db, scope=scope, event=event)
    row = db.added[0]
    assert row.parent_event_id == "ev_parent"


def test_insert_event_actor_fallback_to_scope_user() -> None:
    """When TimelineEvent.actor is None, audit row uses scope.user_id."""
    db = _RecordingSession()
    scope = _scope(user="user_xyz")
    event = _event(actor=None)
    insert_event_in_session(db, scope=scope, event=event)
    audit = db.added[-1]
    assert audit.actor == "user_xyz"


# ---------------------------------------------------------------------------
# 3 — insert_deadline_in_session (declare_deadline).
# ---------------------------------------------------------------------------


def test_insert_deadline_writes_one_row_plus_one_audit() -> None:
    db = _RecordingSession()
    scope = _scope()
    deadline = _deadline()
    insert_deadline_in_session(db, scope=scope, deadline=deadline)
    assert len(db.added) == 2
    audit = db.added[-1]
    assert audit.action == "cognitive_timeline_deadline_declared"
    assert audit.target_kind == "timeline_deadline"
    assert audit.target_id == "dl_1"
    assert audit.details["severity"] == "normal"
    assert audit.details["status"] == "active"


def test_insert_deadline_cross_tenant_rejected() -> None:
    db = _RecordingSession()
    scope = _scope(tenant="tenant_a")
    deadline = _deadline(tenant="tenant_b")
    with pytest.raises(CrossTenantTimelineRejected):
        insert_deadline_in_session(db, scope=scope, deadline=deadline)
    assert db.added == []


@pytest.mark.parametrize("severity", ["soft", "normal", "hard", "critical"])
def test_insert_deadline_accepts_all_4_severities(severity: str) -> None:
    db = _RecordingSession()
    scope = _scope()
    deadline = _deadline(severity=severity)
    insert_deadline_in_session(db, scope=scope, deadline=deadline)
    row = db.added[0]
    assert row.severity == severity


# ---------------------------------------------------------------------------
# 4 — insert_unresolved_in_session (mark_unresolved).
# ---------------------------------------------------------------------------


def test_insert_unresolved_writes_one_row_plus_one_audit() -> None:
    db = _RecordingSession()
    scope = _scope()
    item = _unresolved()
    insert_unresolved_in_session(db, scope=scope, item=item)
    assert len(db.added) == 2
    audit = db.added[-1]
    assert audit.action == "cognitive_timeline_unresolved_marked"
    assert audit.target_kind == "timeline_unresolved_item"
    assert audit.target_id == "ur_1"
    assert audit.details["age_score"] == 0.5


def test_insert_unresolved_cross_tenant_rejected() -> None:
    db = _RecordingSession()
    scope = _scope(tenant="tenant_a")
    item = _unresolved(tenant="tenant_b")
    with pytest.raises(CrossTenantTimelineRejected):
        insert_unresolved_in_session(db, scope=scope, item=item)
    assert db.added == []


# ---------------------------------------------------------------------------
# 5 — DefaultTimelineWriter dormant-by-flag (mocked is_flag_enabled).
# ---------------------------------------------------------------------------


def test_default_timeline_writer_flag_off_returns_none_without_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When cognitive_timeline_enabled is False (default), append()
    is a silent no-op — no DB writes, no audits, no raises."""
    from app.cognitive.timeline.protocols import DefaultTimelineWriter

    monkeypatch.setattr(
        "app.cognitive.feature_flags.is_flag_enabled",
        lambda tenant_id, flag_name: False,
    )
    writer = DefaultTimelineWriter()
    result = writer.append(_event(), _scope())
    assert result is None


def test_default_timeline_writer_flag_off_for_declare_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.cognitive.timeline.protocols import DefaultTimelineWriter

    monkeypatch.setattr(
        "app.cognitive.feature_flags.is_flag_enabled",
        lambda tenant_id, flag_name: False,
    )
    writer = DefaultTimelineWriter()
    result = writer.declare_deadline(_deadline(), _scope())
    assert result is None


def test_default_timeline_writer_flag_off_for_mark_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.cognitive.timeline.protocols import DefaultTimelineWriter

    monkeypatch.setattr(
        "app.cognitive.feature_flags.is_flag_enabled",
        lambda tenant_id, flag_name: False,
    )
    writer = DefaultTimelineWriter()
    result = writer.mark_unresolved(_unresolved(), _scope())
    assert result is None
