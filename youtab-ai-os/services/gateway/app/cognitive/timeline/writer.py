"""Phase 6.2.2 ★ — TimelineWriter production helpers.

Session-bound SQL helpers backing
:class:`app.cognitive.timeline.protocols.DefaultTimelineWriter`. The
split mirrors the Phase 6.1.4 ``lineage.py`` / 6.1.5 ``artifacts.py``
/ 6.1.8 ``compaction.py`` discipline:

* **Pure tenancy guard** — :func:`assert_event_tenant_match` raises
  :class:`CrossTenantTimelineRejected` before any row is added.
* **SQL helpers** — each takes a ``Session`` + a domain shape, writes
  the row + a matching audit row in the same session.
* **Audit emission discipline** — one audit row per write call,
  carrying the 4 audit kinds registered in Commit 6.2.1.

**Tenancy invariant (OWASP A01):** the scope's tenant_id is the
single source of truth; if the event/deadline/item carries a
different tenant_id (typically a bug in the caller, never the
desired path), the operation is REJECTED before any DB mutation.

**Dormant-by-flag rollout:** flag-off behaviour is enforced by
``DefaultTimelineWriter`` upstream — the helpers below assume the
caller has already cleared the gate.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_TIMELINE_DEADLINE_DECLARED,
    COGNITIVE_TIMELINE_EVENT_APPENDED,
    COGNITIVE_TIMELINE_UNRESOLVED_MARKED,
)
from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.timeline.errors import CrossTenantTimelineRejected
from app.cognitive.timeline.models import (
    TimelineDeadline,
    TimelineEvent,
    TimelineUnresolvedItem,
)
from app.db.cognitive_timeline_models import (
    TimelineDeadlineRow,
    TimelineEventRow,
    TimelineUnresolvedItemRow,
)
from app.memory.models import MemoryAudit


# ---------------------------------------------------------------------------
# Tenancy guard.
# ---------------------------------------------------------------------------


def assert_event_tenant_match(scope_tenant: str, row_tenant: str) -> None:
    """Raise :class:`CrossTenantTimelineRejected` if the row's
    ``tenant_id`` does not match the scope's ``tenant_id``."""
    if scope_tenant != row_tenant:
        raise CrossTenantTimelineRejected(
            scope_tenant=scope_tenant,
            row_tenant=row_tenant,
        )


# ---------------------------------------------------------------------------
# 1. append → timeline_event.
# ---------------------------------------------------------------------------


def insert_event_in_session(
    db: Session,
    *,
    scope: TenantScope,
    event: TimelineEvent,
) -> None:
    """Write one timeline_event row + one audit row in the same session.

    Tenancy is enforced via :func:`assert_event_tenant_match` BEFORE
    any ``db.add()`` call; cross-tenant attempts produce zero side
    effects.
    """
    assert_event_tenant_match(scope.tenant_id, event.tenant_id)

    db.add(
        TimelineEventRow(
            event_id=event.event_id,
            tenant_id=event.tenant_id,
            user_id=event.user_id,
            project_id=event.project_id,
            kind=event.kind.value if hasattr(event.kind, "value") else str(event.kind),
            occurred_at=event.occurred_at,
            payload=dict(event.payload or {}),
            actor=event.actor,
            parent_event_id=event.parent_event_id,
        )
    )

    db.add(
        MemoryAudit(
            tenant_id=event.tenant_id,
            actor=event.actor or scope.user_id or "system",
            action=COGNITIVE_TIMELINE_EVENT_APPENDED,
            target_kind="timeline_event",
            target_id=event.event_id,
            details={
                "tenant_id": event.tenant_id,
                "event_id": event.event_id,
                "kind": event.kind.value if hasattr(event.kind, "value") else str(event.kind),
                "project_id": event.project_id,
                "actor": event.actor,
                "parent_event_id": event.parent_event_id,
            },
        )
    )


# ---------------------------------------------------------------------------
# 2. declare_deadline → timeline_deadline.
# ---------------------------------------------------------------------------


def insert_deadline_in_session(
    db: Session,
    *,
    scope: TenantScope,
    deadline: TimelineDeadline,
) -> None:
    """Write one timeline_deadline row + one audit row in the same session."""
    assert_event_tenant_match(scope.tenant_id, deadline.tenant_id)

    db.add(
        TimelineDeadlineRow(
            deadline_id=deadline.deadline_id,
            tenant_id=deadline.tenant_id,
            project_id=deadline.project_id,
            title=deadline.title,
            due_at=deadline.due_at,
            severity=deadline.severity,
            status=deadline.status,
            related_goal_id=deadline.related_goal_id,
        )
    )

    db.add(
        MemoryAudit(
            tenant_id=deadline.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_TIMELINE_DEADLINE_DECLARED,
            target_kind="timeline_deadline",
            target_id=deadline.deadline_id,
            details={
                "tenant_id": deadline.tenant_id,
                "deadline_id": deadline.deadline_id,
                "due_at": deadline.due_at.isoformat()
                if isinstance(deadline.due_at, datetime)
                else str(deadline.due_at),
                "severity": deadline.severity,
                "status": deadline.status,
                "project_id": deadline.project_id,
            },
        )
    )


# ---------------------------------------------------------------------------
# 3. mark_unresolved → timeline_unresolved_item.
# ---------------------------------------------------------------------------


def insert_unresolved_in_session(
    db: Session,
    *,
    scope: TenantScope,
    item: TimelineUnresolvedItem,
) -> None:
    """Write one timeline_unresolved_item row + one audit row in the same session."""
    assert_event_tenant_match(scope.tenant_id, item.tenant_id)

    db.add(
        TimelineUnresolvedItemRow(
            item_id=item.item_id,
            tenant_id=item.tenant_id,
            kind=item.kind,
            raised_at=item.raised_at,
            last_touched_at=item.last_touched_at,
            age_score=item.age_score,
            summary=item.summary,
        )
    )

    db.add(
        MemoryAudit(
            tenant_id=item.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_TIMELINE_UNRESOLVED_MARKED,
            target_kind="timeline_unresolved_item",
            target_id=item.item_id,
            details={
                "tenant_id": item.tenant_id,
                "item_id": item.item_id,
                "kind": item.kind,
                "raised_at": item.raised_at.isoformat()
                if isinstance(item.raised_at, datetime)
                else str(item.raised_at),
                "age_score": item.age_score,
            },
        )
    )


__all__ = [
    "assert_event_tenant_match",
    "insert_deadline_in_session",
    "insert_event_in_session",
    "insert_unresolved_in_session",
]
