"""Phase 6.2.3 ★ — TimelineReader production helpers + TSRL integration.

Session-bound helpers backing
:class:`app.cognitive.timeline.protocols.DefaultTimelineReader`.
This is the second of two ★ load-bearing isolated reviews in
Phase 6.2 — the **TSRL coupling discipline** locks here.

**TSRL composition** (per ADR 0009 + design doc §7):

* :func:`fetch_upcoming_deadlines_in_session` — when called with an
  optional :class:`app.memory.temporal.UserTemporalProfile`, filters
  deadlines to only those whose ``due_at`` falls within the user's
  business-hours window (via TSRL ``derive_context``). Without a
  profile, returns all matching active deadlines.
* :func:`fetch_unresolved_items_in_session` — when called with a
  profile, recomputes ``age_score`` for each item via TSRL
  ``classify_expectation``. The 5-bucket outcome maps to a
  fixed-point age_score (early=0.0, on_time=0.1, late_minor=0.4,
  late_major=0.7, violated=1.0). Without a profile, returns the
  stored age_score verbatim.

**Tenancy invariant (OWASP A01):** every query filters by
``tenant_id``; cross-tenant rows are physically unreachable from
these helpers.

**Bounded execution:** :func:`fetch_events_in_session` truncates
``query.limit`` at :data:`MAX_TIMELINE_QUERY_LIMIT` (default 500
per :mod:`app.cognitive.timeline.limits`).

**No write paths** — these are read-only helpers. Audit emission is
the writer's responsibility (Phase 6.2.2).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.cognitive.protocols.tenant_scope import TenantScope
from app.cognitive.timeline.limits import (
    MAX_DEADLINE_WINDOW_SECONDS,
    MAX_TIMELINE_QUERY_LIMIT,
)
from app.cognitive.timeline.models import (
    TimelineDeadline,
    TimelineEvent,
    TimelineEventKind,
    TimelineQuery,
    TimelineUnresolvedItem,
)
from app.db.cognitive_timeline_models import (
    TimelineDeadlineRow,
    TimelineEventRow,
    TimelineUnresolvedItemRow,
)
from app.memory.temporal import (
    TemporalExpectation,
    UserTemporalProfile,
    classify_expectation,
    derive_context,
)


# ---------------------------------------------------------------------------
# Outcome → age_score mapping (operator-tunable; v1 hand-set bands).
# ---------------------------------------------------------------------------


_AGE_SCORE_BY_OUTCOME: dict[str, float] = {
    "early": 0.0,
    "on_time": 0.1,
    "late_minor": 0.4,
    "late_major": 0.7,
    "violated": 1.0,
}


# ---------------------------------------------------------------------------
# Row → domain conversion.
# ---------------------------------------------------------------------------


def _row_to_event(row: TimelineEventRow) -> TimelineEvent:
    try:
        kind = TimelineEventKind(row.kind)
    except ValueError:
        kind = TimelineEventKind.SYSTEM_EVENT
    return TimelineEvent(
        event_id=row.event_id,
        tenant_id=row.tenant_id,
        user_id=row.user_id,
        project_id=row.project_id,
        kind=kind,
        occurred_at=row.occurred_at,
        payload=dict(row.payload or {}),
        actor=row.actor,
        parent_event_id=row.parent_event_id,
    )


def _row_to_deadline(row: TimelineDeadlineRow) -> TimelineDeadline:
    return TimelineDeadline(
        deadline_id=row.deadline_id,
        tenant_id=row.tenant_id,
        project_id=row.project_id,
        title=row.title,
        due_at=row.due_at,
        severity=row.severity,
        status=row.status,
        related_goal_id=row.related_goal_id,
    )


def _row_to_unresolved(row: TimelineUnresolvedItemRow) -> TimelineUnresolvedItem:
    return TimelineUnresolvedItem(
        item_id=row.item_id,
        tenant_id=row.tenant_id,
        kind=row.kind,
        raised_at=row.raised_at,
        last_touched_at=row.last_touched_at,
        age_score=float(row.age_score or 0.0),
        summary=row.summary,
    )


# ---------------------------------------------------------------------------
# 1. query_events — tenant-scoped event retrieval.
# ---------------------------------------------------------------------------


def fetch_events_in_session(
    db: Session,
    *,
    scope: TenantScope,
    query: TimelineQuery,
) -> list[TimelineEvent]:
    """Tenant-scoped event retrieval.

    Filters: tenant_id (always), project_id (optional), user_id
    (optional), time window (optional), kinds (optional). Limit is
    truncated to :data:`MAX_TIMELINE_QUERY_LIMIT`.

    The query's ``tenant_id`` must match the scope's ``tenant_id``;
    any mismatch returns ``[]`` (caller bug — no surprise data leak).
    """
    if query.tenant_id != scope.tenant_id:
        return []

    effective_limit = min(query.limit, MAX_TIMELINE_QUERY_LIMIT)

    stmt = select(TimelineEventRow).where(
        TimelineEventRow.tenant_id == scope.tenant_id
    )
    if query.user_id is not None:
        stmt = stmt.where(TimelineEventRow.user_id == query.user_id)
    if query.project_id is not None:
        stmt = stmt.where(TimelineEventRow.project_id == query.project_id)
    if query.since is not None:
        stmt = stmt.where(TimelineEventRow.occurred_at >= query.since)
    if query.until is not None:
        stmt = stmt.where(TimelineEventRow.occurred_at <= query.until)
    if query.kinds:
        kind_values = [k.value for k in query.kinds]
        stmt = stmt.where(TimelineEventRow.kind.in_(kind_values))
    stmt = stmt.order_by(TimelineEventRow.occurred_at.desc()).limit(effective_limit)

    rows = db.execute(stmt).scalars().all()
    return [_row_to_event(r) for r in rows]


# ---------------------------------------------------------------------------
# 2. upcoming_deadlines — tenant-scoped + TSRL business-hours filter.
# ---------------------------------------------------------------------------


def fetch_upcoming_deadlines_in_session(
    db: Session,
    *,
    scope: TenantScope,
    within_seconds: int,
    profile: UserTemporalProfile | None = None,
    now: datetime | None = None,
) -> list[TimelineDeadline]:
    """Fetch active deadlines whose ``due_at`` falls in
    ``[now, now + within_seconds]``.

    When ``profile`` is provided, deadlines are further filtered to
    those whose ``due_at`` falls within the user's business hours
    (via TSRL :func:`derive_context`). When ``profile`` is None,
    returns all matching active deadlines.

    ``within_seconds`` is bounded by
    :data:`MAX_DEADLINE_WINDOW_SECONDS` (default 30 days). Wider
    requests get silently truncated.
    """
    effective_within = min(within_seconds, MAX_DEADLINE_WINDOW_SECONDS)
    base_now = now or datetime.now(timezone.utc)
    window_end = base_now + timedelta(seconds=effective_within)

    stmt = (
        select(TimelineDeadlineRow)
        .where(TimelineDeadlineRow.tenant_id == scope.tenant_id)
        .where(TimelineDeadlineRow.status == "active")
        .where(TimelineDeadlineRow.due_at >= base_now)
        .where(TimelineDeadlineRow.due_at <= window_end)
        .order_by(TimelineDeadlineRow.due_at)
    )
    rows = db.execute(stmt).scalars().all()
    deadlines = [_row_to_deadline(r) for r in rows]

    if profile is None:
        return deadlines

    # TSRL business-hours filter.
    business_hours_only: list[TimelineDeadline] = []
    for deadline in deadlines:
        ctx = derive_context(deadline.due_at, profile)
        if ctx.is_business_hours:
            business_hours_only.append(deadline)
    return business_hours_only


# ---------------------------------------------------------------------------
# 3. unresolved_items — tenant-scoped + TSRL age_score recompute.
# ---------------------------------------------------------------------------


def fetch_unresolved_items_in_session(
    db: Session,
    *,
    scope: TenantScope,
    min_age_score: float = 0.0,
    profile: UserTemporalProfile | None = None,
    now: datetime | None = None,
) -> list[TimelineUnresolvedItem]:
    """Fetch unresolved items whose age_score >= ``min_age_score``.

    When ``profile`` is provided, the age_score of each returned
    item is RECOMPUTED on read via TSRL :func:`classify_expectation`
    (expected_at=raised_at, observed_at=now, profile=profile). The
    5-bucket outcome maps to a fixed-point age_score:

    * early    → 0.0
    * on_time  → 0.1
    * late_minor → 0.4
    * late_major → 0.7
    * violated  → 1.0

    The `min_age_score` filter applies AFTER recomputation (the more
    actionable view). Without a profile, the stored age_score is
    returned verbatim and the filter applies as stored.
    """
    stmt = (
        select(TimelineUnresolvedItemRow)
        .where(TimelineUnresolvedItemRow.tenant_id == scope.tenant_id)
        .order_by(TimelineUnresolvedItemRow.age_score.desc())
    )
    rows = db.execute(stmt).scalars().all()
    items = [_row_to_unresolved(r) for r in rows]

    if profile is not None:
        base_now = now or datetime.now(timezone.utc)
        recomputed: list[TimelineUnresolvedItem] = []
        for item in items:
            expectation = TemporalExpectation(
                expected_at=item.raised_at,
                observed_at=base_now,
                profile=profile,
            )
            result = classify_expectation(expectation)
            new_score = _AGE_SCORE_BY_OUTCOME.get(result.outcome, item.age_score)
            recomputed.append(item.model_copy(update={"age_score": new_score}))
        items = recomputed

    return [i for i in items if i.age_score >= min_age_score]


__all__ = [
    "fetch_events_in_session",
    "fetch_unresolved_items_in_session",
    "fetch_upcoming_deadlines_in_session",
]
