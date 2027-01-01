"""Phase 6.3.2 — GoalStack read helpers (session-bound).

Mirrors :mod:`app.cognitive.timeline.reader` (Phase 6.2.3)
discipline. All readers filter by ``scope.tenant_id`` BEFORE
materialising rows; cross-tenant rows are filtered at the SQL
layer (not in Python) so the leakage surface is zero.

**Limits honoured:**

* :meth:`current_goals` truncates at :data:`MAX_ACTIVE_GOALS_PER_USER`.
* :meth:`goal_lineage` bounded by :data:`MAX_GOAL_LINEAGE_DEPTH`.
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.cognitive.concepts.limits import (
    MAX_ACTIVE_GOALS_PER_USER,
    MAX_GOAL_LINEAGE_DEPTH,
)
from app.cognitive.concepts.models import Goal, GoalProvenance, GoalStatus
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_concept_models import ConceptGoalRow


def _row_to_goal(row: ConceptGoalRow) -> Goal:
    """Rehydrate an ORM row into a :class:`Goal` Pydantic shape."""
    return Goal(
        goal_id=row.goal_id,
        tenant_id=row.tenant_id,
        user_id=row.user_id,
        statement=row.statement,
        status=GoalStatus(row.status),
        provenance=GoalProvenance(row.provenance),
        parent_goal_id=row.parent_goal_id,
        priority=row.priority,
        declared_at=row.declared_at,
        last_touched_at=row.last_touched_at,
        deadline_id=row.deadline_id,
        metadata=dict(row.metadata_ or {}),
    )


def current_goals_in_session(
    db: Session,
    *,
    scope: TenantScope,
    user_id: str | None = None,
) -> list[Goal]:
    """Return active + blocked goals for the tenant (optionally filtered by user_id).

    Sorted by (priority DESC, last_touched_at DESC). Truncated at
    :data:`MAX_ACTIVE_GOALS_PER_USER`.
    """
    q = db.query(ConceptGoalRow).filter(
        ConceptGoalRow.tenant_id == scope.tenant_id,
        ConceptGoalRow.status.in_(("active", "blocked")),
    )
    if user_id is not None:
        q = q.filter(ConceptGoalRow.user_id == user_id)
    q = q.order_by(
        ConceptGoalRow.priority.desc(),
        ConceptGoalRow.last_touched_at.desc(),
    ).limit(MAX_ACTIVE_GOALS_PER_USER)
    return [_row_to_goal(r) for r in q.all()]


def get_goal_in_session(
    db: Session,
    *,
    scope: TenantScope,
    goal_id: str,
) -> Goal | None:
    """Return one :class:`Goal` by id; tenant-scoped."""
    row = (
        db.query(ConceptGoalRow)
        .filter(
            ConceptGoalRow.goal_id == goal_id,
            ConceptGoalRow.tenant_id == scope.tenant_id,
        )
        .one_or_none()
    )
    return _row_to_goal(row) if row is not None else None


def goal_lineage_in_session(
    db: Session,
    *,
    scope: TenantScope,
    goal_id: str,
) -> list[Goal]:
    """Walk the ``parent_goal_id`` chain upward from the given goal.

    Returns the list ordered from CHILD (input goal) to ROOT.
    Bounded by :data:`MAX_GOAL_LINEAGE_DEPTH`. Cycles (data
    corruption) are detected via a visited set; beyond the depth
    cap the walk simply stops + returns what it has (no exception
    — graceful degradation for observability).
    """
    visited: set[str] = set()
    chain: list[Goal] = []
    current_id = goal_id
    for _ in range(MAX_GOAL_LINEAGE_DEPTH):
        if current_id in visited:
            break
        visited.add(current_id)
        row = (
            db.query(ConceptGoalRow)
            .filter(
                ConceptGoalRow.goal_id == current_id,
                ConceptGoalRow.tenant_id == scope.tenant_id,
            )
            .one_or_none()
        )
        if row is None:
            break
        chain.append(_row_to_goal(row))
        if row.parent_goal_id is None:
            break
        current_id = row.parent_goal_id
    return chain


__all__ = [
    "current_goals_in_session",
    "get_goal_in_session",
    "goal_lineage_in_session",
]
