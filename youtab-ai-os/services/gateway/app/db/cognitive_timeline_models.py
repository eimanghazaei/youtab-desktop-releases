"""Phase 6.2 Commit 6.2.1 — ORM for the Timeline Intelligence Engine.

Mirrors migration 0024. Two property tests in
``tests/cognitive/test_timeline_schema.py`` keep this module, the
migration, and the canonical enums in
``app.cognitive.timeline.models`` in lockstep:

1. ``test_timeline_event_kind_set_consistent_across_layers`` — the
   7-value set is identical across migration constant,
   :class:`TimelineEventKind` enum, and ORM CheckConstraint.
2. ``test_deadline_severity_status_sets_consistent`` — the 4-value
   severity + 4-value status sets are identical across migration +
   ORM.

Composition discipline (ADR 0009): timeline tables are first-class
event-time substrate. ``CausalLink`` is NOT a new ORM class here —
it composes with :class:`app.db.cognitive_memory_models.MemoryEngineering`
via ``engineering_kind="causal_event"``. The 1:1 mapping between
:class:`app.cognitive.timeline.models.CausalLink` and
:class:`app.memory.engineering_payloads.CausalEventMemoryPayload`
is property-tested.
"""
from __future__ import annotations

from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Float,
    Index,
    JSON,
    String,
    func,
)

from app.db.database import Base


TIMELINE_EVENT_KINDS: tuple[str, ...] = (
    "user_action",
    "agent_action",
    "system_event",
    "deadline",
    "goal_state_change",
    "approval_decision",
    "external_trigger",
)
"""The 7 canonical timeline event kinds (Phase 6.0.2 enum, locked at 6.2.1)."""


DEADLINE_SEVERITIES: tuple[str, ...] = ("soft", "normal", "hard", "critical")
DEADLINE_STATUSES: tuple[str, ...] = ("active", "met", "missed", "cancelled")


def _check_in(column: str, values: tuple[str, ...], name: str) -> CheckConstraint:
    quoted = ", ".join(f"'{v}'" for v in sorted(values))
    return CheckConstraint(f"{column} IN ({quoted})", name=name)


class TimelineEventRow(Base):
    """First-class append-only event row on the timeline."""

    __tablename__ = "timeline_event"

    event_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    user_id = Column(String(64), nullable=True)
    project_id = Column(String(64), nullable=True)
    kind = Column(String(32), nullable=False)
    occurred_at = Column(DateTime(timezone=True), nullable=False)
    payload = Column(JSON, nullable=False, server_default="{}")
    actor = Column(String(64), nullable=True)
    parent_event_id = Column(String(64), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        _check_in("kind", TIMELINE_EVENT_KINDS, "ck_timeline_event_kind"),
        Index("ix_timeline_event_tenant_time", "tenant_id", "occurred_at"),
        Index(
            "ix_timeline_event_tenant_project_time",
            "tenant_id",
            "project_id",
            "occurred_at",
        ),
        Index(
            "ix_timeline_event_tenant_kind_time",
            "tenant_id",
            "kind",
            "occurred_at",
        ),
        Index("ix_timeline_event_parent", "parent_event_id"),
    )


class TimelineDeadlineRow(Base):
    """A declared deadline on the timeline."""

    __tablename__ = "timeline_deadline"

    deadline_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    project_id = Column(String(64), nullable=True)
    title = Column(String(256), nullable=False)
    due_at = Column(DateTime(timezone=True), nullable=False)
    severity = Column(String(16), nullable=False, server_default="normal")
    status = Column(String(16), nullable=False, server_default="active")
    related_goal_id = Column(String(64), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        _check_in("severity", DEADLINE_SEVERITIES, "ck_timeline_deadline_severity"),
        _check_in("status", DEADLINE_STATUSES, "ck_timeline_deadline_status"),
        Index("ix_timeline_deadline_tenant_due", "tenant_id", "due_at"),
        Index(
            "ix_timeline_deadline_tenant_status_due",
            "tenant_id",
            "status",
            "due_at",
        ),
    )


class TimelineUnresolvedItemRow(Base):
    """An open ageing item on the timeline.

    ``age_score`` is bounded to [0.0, 1.0] (CHECK constraint). Phase 6.2.3
    recomputes the score on read via TSRL ``classify_expectation``
    semantics; the stored value is the last-written snapshot.
    """

    __tablename__ = "timeline_unresolved_item"

    item_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False)
    kind = Column(String(32), nullable=False)
    raised_at = Column(DateTime(timezone=True), nullable=False)
    last_touched_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    age_score = Column(Float, nullable=False, server_default="0.0")
    summary = Column(String(512), nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "age_score >= 0.0 AND age_score <= 1.0",
            name="ck_timeline_unresolved_age_score_bounds",
        ),
        Index(
            "ix_timeline_unresolved_tenant_age",
            "tenant_id",
            "age_score",
        ),
        Index(
            "ix_timeline_unresolved_tenant_touched",
            "tenant_id",
            "last_touched_at",
        ),
    )


__all__ = [
    "DEADLINE_SEVERITIES",
    "DEADLINE_STATUSES",
    "TIMELINE_EVENT_KINDS",
    "TimelineDeadlineRow",
    "TimelineEventRow",
    "TimelineUnresolvedItemRow",
]
