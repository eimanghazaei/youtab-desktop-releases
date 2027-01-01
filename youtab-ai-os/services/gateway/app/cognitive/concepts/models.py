"""Human Concept Understanding shapes.

Phase 6.0.2 declares the shapes; Phase 6.3 wires the detectors + miner
+ goal-stack store.

**Behavioural-understanding discipline** (per COGNITION_DIRECTION §3.5
+ §5 anti-pattern guard): these shapes capture **patterns** that help
the platform interact usefully (intent shape, urgency signal, decision
style). They do **not** simulate emotion or anthropomorphic state.
``StressSignal`` is named for the observable behaviour pattern — not a
claim that the agent "feels" anything.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class GoalStatus(str, Enum):
    ACTIVE = "active"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    ABANDONED = "abandoned"
    DEFERRED = "deferred"


class GoalProvenance(str, Enum):
    """Where the goal came from. Inferred goals MUST be flagged so the
    UI / consumers do not treat them as user-asserted."""

    USER_ASSERTED = "user_asserted"
    INFERRED = "inferred"
    DECOMPOSED = "decomposed"
    """Sub-goal decomposed by a planner role from a parent goal."""


class Goal(BaseModel):
    model_config = ConfigDict(frozen=True)

    goal_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str | None = Field(default=None, max_length=64)

    statement: str = Field(..., min_length=1, max_length=1024)
    status: GoalStatus
    provenance: GoalProvenance

    parent_goal_id: str | None = Field(default=None, max_length=64)
    """For ``DECOMPOSED`` goals."""

    priority: int = Field(default=50, ge=0, le=100)
    declared_at: datetime
    last_touched_at: datetime
    deadline_id: str | None = Field(default=None, max_length=64)
    """Optional link to a :class:`TimelineDeadline`."""

    metadata: dict[str, Any] = Field(default_factory=dict)


class IntentSignal(BaseModel):
    """A detected user-intent shape for the current interaction.

    Captures pattern, not emotion. ``shape`` values: ``quick_lookup`` /
    ``deep_investigation`` / ``emergency_fix`` / ``refactor`` /
    ``strategic_decision`` / ``exploration`` / ``maintenance``.
    """

    model_config = ConfigDict(frozen=True)

    signal_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str
    user_id: str | None = None
    shape: str = Field(..., min_length=1, max_length=32)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    detected_at: datetime
    evidence_refs: tuple[str, ...] = Field(default=())


class StressSignal(BaseModel):
    """Detected urgency / overload pattern. NOT a claim about emotion —
    a behavioural signal that lets the platform shape its response
    speed + verbosity appropriately.
    """

    model_config = ConfigDict(frozen=True)

    signal_id: str
    tenant_id: str
    user_id: str | None = None
    pattern: str = Field(..., max_length=32)
    """e.g. ``high_urgency``, ``overload``, ``time_pressure``, ``calm``."""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    detected_at: datetime
    evidence_refs: tuple[str, ...] = Field(default=())


class TrustScore(BaseModel):
    """How much latitude the platform grants a given (user, action_class)
    pair. Higher = more autonomous; lower = more human-confirmation gates.

    Trust is earned + lost from observed outcomes (acceptance / reverts
    on Project Edit Mode diffs, approval-queue decisions, etc.). The
    trust score feeds the cognitive loop's plan + act steps.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: str
    user_id: str
    action_class: str = Field(..., max_length=64)
    score: float = Field(..., ge=0.0, le=1.0)
    sample_size: int = Field(default=0, ge=0)
    last_updated_at: datetime


class DecisionPattern(BaseModel):
    """A recurring decision style observed for a user.

    e.g. "prefers options over recommendations", "prefers terse",
    "wants reasoning shown first". These feed presentation choices, not
    decision logic.
    """

    model_config = ConfigDict(frozen=True)

    pattern_id: str
    tenant_id: str
    user_id: str
    dimension: str = Field(..., max_length=32)
    """e.g. ``presentation_style``, ``risk_appetite``,
    ``review_thoroughness``."""
    value: str = Field(..., max_length=64)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    sample_size: int = Field(default=0, ge=0)
    last_updated_at: datetime


__all__ = [
    "DecisionPattern",
    "Goal",
    "GoalProvenance",
    "GoalStatus",
    "IntentSignal",
    "StressSignal",
    "TrustScore",
]
