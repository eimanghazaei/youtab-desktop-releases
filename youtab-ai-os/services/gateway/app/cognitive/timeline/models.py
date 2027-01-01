"""Frozen shapes for timeline events / deadlines / causal links.

Phase 6.0.2 declares the shapes; the storage + retrieval implementation
lands in Phase 6.2.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TimelineEventKind(str, Enum):
    """Coarse event taxonomy. Open enum — Phase 6.2 may add values
    without breaking the protocol contract."""

    USER_ACTION = "user_action"
    AGENT_ACTION = "agent_action"
    SYSTEM_EVENT = "system_event"
    DEADLINE = "deadline"
    GOAL_STATE_CHANGE = "goal_state_change"
    APPROVAL_DECISION = "approval_decision"
    EXTERNAL_TRIGGER = "external_trigger"


class TimelineEvent(BaseModel):
    """One append-only event on the timeline."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str | None = Field(default=None, max_length=64)
    project_id: str | None = Field(default=None, max_length=64)

    kind: TimelineEventKind
    occurred_at: datetime
    payload: dict[str, Any] = Field(default_factory=dict)

    actor: str | None = Field(default=None, max_length=64)
    """``user_id`` or ``agent_id`` that produced the event."""

    parent_event_id: str | None = Field(default=None, max_length=64)
    """Direct parent — distinct from causal links which are
    derived/inferred."""


class TimelineDeadline(BaseModel):
    """A future-pointing deadline carried on the timeline."""

    model_config = ConfigDict(frozen=True)

    deadline_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    project_id: str | None = Field(default=None, max_length=64)

    title: str = Field(..., min_length=1, max_length=256)
    due_at: datetime
    severity: str = Field(default="normal", max_length=16)
    """e.g. ``soft`` / ``normal`` / ``hard`` / ``critical``."""
    status: str = Field(default="active", max_length=16)
    """e.g. ``active`` / ``met`` / ``missed`` / ``cancelled``."""
    related_goal_id: str | None = Field(default=None, max_length=64)


class TimelineUnresolvedItem(BaseModel):
    """A task / question / approval that is still open and ageing."""

    model_config = ConfigDict(frozen=True)

    item_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    kind: str = Field(..., max_length=32)
    """e.g. ``open_question``, ``pending_approval``, ``blocked_task``."""
    raised_at: datetime
    last_touched_at: datetime
    age_score: float = Field(default=0.0, ge=0.0, le=1.0)
    """Normalised staleness score; computed by Phase 6.2."""
    summary: str = Field(..., min_length=1, max_length=512)


class CausalLink(BaseModel):
    """A directional link from one event to another the timeline
    engine considers causal.

    Phase 6.2 produces these links from inference; Phase 6.0 just
    declares the shape so downstream consumers (loop, planning,
    approval-workflow) can type-hint against it.
    """

    model_config = ConfigDict(frozen=True)

    link_id: str = Field(..., min_length=1, max_length=64)
    from_event_id: str
    to_event_id: str
    relation: str = Field(..., max_length=32)
    """e.g. ``caused``, ``enabled``, ``blocked``, ``triggered``."""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_refs: tuple[str, ...] = Field(default=())


class TimelineQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str | None = None
    project_id: str | None = None
    since: datetime | None = None
    until: datetime | None = None
    kinds: tuple[TimelineEventKind, ...] = Field(default=())
    limit: int = Field(default=50, ge=1, le=500)


__all__ = [
    "CausalLink",
    "TimelineDeadline",
    "TimelineEvent",
    "TimelineEventKind",
    "TimelineQuery",
    "TimelineUnresolvedItem",
]
