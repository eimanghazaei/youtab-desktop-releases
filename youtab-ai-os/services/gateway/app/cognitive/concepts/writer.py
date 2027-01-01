"""Phase 6.3.2 — GoalStack write helpers (session-bound).

Mirrors :mod:`app.cognitive.timeline.writer` (Phase 6.2.2) +
:mod:`app.cognitive.loop._driver` (Phase 6.4.2) discipline:

* **Pure tenancy guard** — :func:`assert_concept_tenant_match`
  raises :class:`CrossTenantConceptRejected` BEFORE any
  ``db.add()``.
* **Session-bound helpers** — each takes a ``Session`` + a domain
  shape, writes the row + a matching audit row in the same session.
* **Audit emission discipline** — one audit row per write call,
  using the 2 goal-related kinds registered in Commit 6.3.1
  (``cognitive_concept_goal_declared`` +
  ``cognitive_concept_goal_status_changed``). ``link_to_deadline``
  reuses ``goal_status_changed`` since it's a goal-mutation event
  (the audit details carry the deadline_id transition).

**Tenancy invariant (OWASP A01):** the scope's tenant_id is the
single source of truth; if the goal carries a different tenant_id
(typically a bug in the caller, never the desired path), the
operation is REJECTED before any DB mutation.

**Dormant-by-flag rollout:** flag-off behaviour is enforced by
``DefaultGoalStackWriter`` upstream — the helpers below assume the
caller has already cleared the gate.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.admin.safety_controls.audit_kinds import (
    COGNITIVE_CONCEPT_GOAL_DECLARED,
    COGNITIVE_CONCEPT_GOAL_STATUS_CHANGED,
)
from app.cognitive.concepts.errors import CrossTenantConceptRejected
from app.cognitive.concepts.models import Goal
from app.cognitive.protocols.tenant_scope import TenantScope
from app.db.cognitive_concept_models import ConceptGoalRow
from app.memory.models import MemoryAudit


# ---------------------------------------------------------------------------
# Tenancy guard.
# ---------------------------------------------------------------------------


def assert_concept_tenant_match(scope_tenant: str, row_tenant: str) -> None:
    """Raise :class:`CrossTenantConceptRejected` if the row's
    ``tenant_id`` does not match the scope's ``tenant_id``."""
    if scope_tenant != row_tenant:
        raise CrossTenantConceptRejected(
            scope_tenant=scope_tenant,
            row_tenant=row_tenant,
        )


# ---------------------------------------------------------------------------
# 1. declare_goal → concept_goal.
# ---------------------------------------------------------------------------


def insert_goal_in_session(
    db: Session,
    *,
    scope: TenantScope,
    goal: Goal,
) -> None:
    """Write one concept_goal row + one audit row in the same session.

    Tenancy is enforced via :func:`assert_concept_tenant_match`
    BEFORE any ``db.add()`` call; cross-tenant attempts produce zero
    side effects.
    """
    assert_concept_tenant_match(scope.tenant_id, goal.tenant_id)

    db.add(
        ConceptGoalRow(
            goal_id=goal.goal_id,
            tenant_id=goal.tenant_id,
            user_id=goal.user_id,
            statement=goal.statement,
            status=(
                goal.status.value if hasattr(goal.status, "value") else str(goal.status)
            ),
            provenance=(
                goal.provenance.value
                if hasattr(goal.provenance, "value")
                else str(goal.provenance)
            ),
            parent_goal_id=goal.parent_goal_id,
            priority=goal.priority,
            declared_at=goal.declared_at,
            last_touched_at=goal.last_touched_at,
            deadline_id=goal.deadline_id,
            metadata_=dict(goal.metadata or {}),
        )
    )

    db.add(
        MemoryAudit(
            tenant_id=goal.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_CONCEPT_GOAL_DECLARED,
            target_kind="concept_goal",
            target_id=goal.goal_id,
            details={
                "tenant_id": goal.tenant_id,
                "goal_id": goal.goal_id,
                "user_id": goal.user_id,
                "provenance": (
                    goal.provenance.value
                    if hasattr(goal.provenance, "value")
                    else str(goal.provenance)
                ),
                "priority": goal.priority,
                "deadline_id": goal.deadline_id,
            },
        )
    )


# ---------------------------------------------------------------------------
# 2. update_status → mutation + audit.
# ---------------------------------------------------------------------------


def update_goal_status_in_session(
    db: Session,
    *,
    scope: TenantScope,
    goal_id: str,
    new_status: str,
) -> None:
    """Update one concept_goal row's status + write audit row.

    Reads the existing row to capture ``old_status`` (audit
    forensics) + cross-tenant check before mutation. If the row
    does not exist (or is in a different tenant), raises
    :class:`GoalNotFound` / :class:`CrossTenantConceptRejected`
    BEFORE any mutation.
    """
    from app.cognitive.concepts.errors import GoalNotFound

    row = (
        db.query(ConceptGoalRow)
        .filter(ConceptGoalRow.goal_id == goal_id)
        .one_or_none()
    )
    if row is None:
        raise GoalNotFound(f"goal_id={goal_id!r} not found")
    assert_concept_tenant_match(scope.tenant_id, row.tenant_id)

    old_status = row.status
    row.status = new_status
    row.last_touched_at = datetime.now(timezone.utc)

    db.add(
        MemoryAudit(
            tenant_id=row.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_CONCEPT_GOAL_STATUS_CHANGED,
            target_kind="concept_goal",
            target_id=goal_id,
            details={
                "tenant_id": row.tenant_id,
                "goal_id": goal_id,
                "old_status": old_status,
                "new_status": new_status,
                "user_id": row.user_id,
            },
        )
    )


# ---------------------------------------------------------------------------
# 3. link_to_deadline → mutation + audit.
# ---------------------------------------------------------------------------


def link_goal_to_deadline_in_session(
    db: Session,
    *,
    scope: TenantScope,
    goal_id: str,
    deadline_id: str,
) -> None:
    """Set ``concept_goal.deadline_id`` + write audit row.

    The loose FK to ``timeline_deadline.deadline_id`` is validated
    at the app layer (no SQL FK constraint per design doc §4 to
    keep concept_goal independent of timeline schema for
    pluggable-runtime deployments). Tenancy + existence checks
    happen BEFORE mutation.
    """
    from app.cognitive.concepts.errors import GoalNotFound

    row = (
        db.query(ConceptGoalRow)
        .filter(ConceptGoalRow.goal_id == goal_id)
        .one_or_none()
    )
    if row is None:
        raise GoalNotFound(f"goal_id={goal_id!r} not found")
    assert_concept_tenant_match(scope.tenant_id, row.tenant_id)

    old_deadline_id = row.deadline_id
    row.deadline_id = deadline_id
    row.last_touched_at = datetime.now(timezone.utc)

    db.add(
        MemoryAudit(
            tenant_id=row.tenant_id,
            actor=scope.user_id or "system",
            action=COGNITIVE_CONCEPT_GOAL_STATUS_CHANGED,
            target_kind="concept_goal",
            target_id=goal_id,
            details={
                "tenant_id": row.tenant_id,
                "goal_id": goal_id,
                "transition": "deadline_link",
                "old_deadline_id": old_deadline_id,
                "new_deadline_id": deadline_id,
                "user_id": row.user_id,
            },
        )
    )


__all__ = [
    "assert_concept_tenant_match",
    "insert_goal_in_session",
    "link_goal_to_deadline_in_session",
    "update_goal_status_in_session",
]
