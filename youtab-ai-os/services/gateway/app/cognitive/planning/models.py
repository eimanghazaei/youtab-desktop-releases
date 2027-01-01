"""Planning shapes — Phase 6.0.8 (per COGNITION_DIRECTION §3.8).

Long-horizon planning is **deliberative**, not reactive. Per the
cognition direction lock:

> ReAct is reactive ("think → act → observe → repeat"); cognitive
> planning is deliberative ("design the plan, execute under
> supervision, revise on observed failure").

Plans are DAGs of typed steps with dependency tracking, preconditions,
expected outputs, checkpoint reasoning, rollback awareness, and
graceful degradation. Phase 6.0.8 ships shapes; Phase 6.4 wires the
loop's plan-step.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.cognitive.constraint_aware_execution.models import (
    ConstraintEnvelope,
)


# ===========================================================================
# Status + reversibility classification.
# ===========================================================================


class PlanStatus(str, Enum):
    DRAFT = "draft"
    SUBMITTED = "submitted"
    EXECUTING = "executing"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"
    STALLED = "stalled"


class PlanStepStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    """All dependencies satisfied; awaiting execution."""
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    AWAITING_APPROVAL = "awaiting_approval"
    """Step is irreversible and gated by approval workflow (Phase 6.7)."""


class StepReversibility(str, Enum):
    REVERSIBLE = "reversible"
    """Can be undone by running an inverse step."""
    IRREVERSIBLE = "irreversible"
    """Cannot be undone (e.g. deploy-to-prod, outbound message,
    financial transaction)."""
    COMPENSATABLE = "compensatable"
    """Not directly reversible, but a compensating action exists
    (saga pattern)."""


# ===========================================================================
# Plan steps.
# ===========================================================================


class PlanDependency(BaseModel):
    """One directed dependency between two plan steps."""

    model_config = ConfigDict(frozen=True)

    from_step_id: str = Field(..., min_length=1, max_length=64)
    to_step_id: str = Field(..., min_length=1, max_length=64)
    kind: str = Field(default="sequential", max_length=32)
    """e.g. ``sequential``, ``output_feeds_input``, ``shared_resource``."""


class PlanStep(BaseModel):
    """One step in a :class:`Plan`."""

    model_config = ConfigDict(frozen=True)

    step_id: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1, max_length=2048)
    action_kind: str = Field(..., min_length=1, max_length=64)
    """Maps to ``ExecutableAction.action_kind`` in
    :mod:`app.cognitive.constraint_aware_execution`."""

    preconditions: tuple[str, ...] = Field(default=())
    """Free-form preconditions (e.g. ``database_reachable``,
    ``approval_granted``)."""
    expected_outputs: tuple[str, ...] = Field(default=())
    """Free-form output keys this step produces."""

    reversibility: StepReversibility = StepReversibility.REVERSIBLE
    compensation_step_id: str | None = Field(default=None, max_length=64)
    """When ``reversibility=COMPENSATABLE``, the saga-pattern
    inverse step."""

    constraint_envelope: ConstraintEnvelope | None = Field(default=None)
    """Per-step envelope. If None, the plan-level envelope applies."""

    status: PlanStepStatus = PlanStepStatus.PENDING
    metadata: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    """A deliberative plan — DAG of steps + dependencies.

    Per :doc:`COGNITION_DIRECTION` §3.8: long-horizon planning is
    deliberative, not reactive. The plan representation is the
    structural object Phase 6.4 cognitive loop's plan-step produces
    and Phase 6.7 approval workflow gates on for irreversible steps.
    """

    model_config = ConfigDict(frozen=True)

    plan_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    goal_summary: str = Field(..., min_length=1, max_length=2048)

    steps: tuple[PlanStep, ...] = Field(default=())
    dependencies: tuple[PlanDependency, ...] = Field(default=())

    status: PlanStatus = PlanStatus.DRAFT
    constraint_envelope: ConstraintEnvelope | None = Field(default=None)
    """Plan-level envelope. Per-step envelopes override when present."""

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    revision: int = Field(default=1, ge=1)
    """Bumped on every edit. Used by checkpoint staleness check."""


# ===========================================================================
# Checkpoints + failure shapes.
# ===========================================================================


class PlanCheckpoint(BaseModel):
    """A captured state of plan execution.

    Phase 6.7 approval workflow consumes checkpoints to surface "where
    are we now?" to human reviewers. Phase 7.K approval-queue UI
    renders them.
    """

    model_config = ConfigDict(frozen=True)

    checkpoint_id: str = Field(..., min_length=1, max_length=64)
    plan_id: str = Field(..., min_length=1, max_length=64)
    plan_revision: int = Field(..., ge=1)

    completed_step_ids: tuple[str, ...] = Field(default=())
    in_flight_step_ids: tuple[str, ...] = Field(default=())
    blocked_step_ids: tuple[str, ...] = Field(default=())
    """Steps whose dependencies are unsatisfied AND whose preconditions
    have failed."""

    pending_approval_step_ids: tuple[str, ...] = Field(default=())

    captured_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class PlanFailure(BaseModel):
    """Structured failure record."""

    model_config = ConfigDict(frozen=True)

    plan_id: str = Field(..., min_length=1, max_length=64)
    failing_step_id: str = Field(..., min_length=1, max_length=64)
    failure_kind: str = Field(..., max_length=64)
    """e.g. ``precondition_unmet``, ``constraint_violated``,
    ``downstream_dependency_failed``, ``unrecoverable_exception``."""
    rationale: str = Field(..., max_length=4096)
    proposed_alternative_step_ids: tuple[str, ...] = Field(default=())
    """When the loop's degrade-step proposes alternatives, listed here."""


__all__ = [
    "Plan",
    "PlanCheckpoint",
    "PlanDependency",
    "PlanFailure",
    "PlanStatus",
    "PlanStep",
    "PlanStepStatus",
    "StepReversibility",
]
