"""``cognitive/planning/`` — Phase 6.0.8 deliberative planning skeleton.

Per :doc:`COGNITION_DIRECTION` §3.8: long-horizon planning is
**deliberative** ("design the plan, execute under supervision, revise
on observed failure"), not reactive (ReAct-style).

Five protocols + 8 shapes covering plan DAG representation, step
dependency resolution, checkpoint reasoning, rollback policy,
degradation strategy.

Skeleton-only at Phase 6.0.8. Phase 6.4 wires the loop's plan-step;
Phase 6.7 wires the approval-workflow gates for irreversible steps.

Depends on :mod:`app.cognitive.constraint_aware_execution`
(:class:`ConstraintEnvelope`) and :mod:`app.cognitive.architecture_intent`
per the capability-graph manifest.
"""
from __future__ import annotations

from app.cognitive.planning.errors import (
    CognitivePlanningError,
    PlanCheckpointStale,
    PlanInvalid,
    PlanStepDependencyCycle,
    RollbackNotPermitted,
)
from app.cognitive.planning.models import (
    Plan,
    PlanCheckpoint,
    PlanDependency,
    PlanFailure,
    PlanStatus,
    PlanStep,
    PlanStepStatus,
    StepReversibility,
)
from app.cognitive.planning.protocols import (
    CheckpointReasoner,
    DefaultCheckpointReasoner,
    DefaultDegradationStrategy,
    DefaultPlanRepresentation,
    DefaultPlanStepDependencyResolver,
    DefaultRollbackPolicy,
    DegradationStrategy,
    PlanRepresentation,
    PlanStepDependencyResolver,
    RollbackPolicy,
)


__all__ = [
    "CheckpointReasoner",
    "CognitivePlanningError",
    "DefaultCheckpointReasoner",
    "DefaultDegradationStrategy",
    "DefaultPlanRepresentation",
    "DefaultPlanStepDependencyResolver",
    "DefaultRollbackPolicy",
    "DegradationStrategy",
    "Plan",
    "PlanCheckpoint",
    "PlanCheckpointStale",
    "PlanDependency",
    "PlanFailure",
    "PlanInvalid",
    "PlanRepresentation",
    "PlanStatus",
    "PlanStep",
    "PlanStepDependencyCycle",
    "PlanStepDependencyResolver",
    "PlanStepStatus",
    "RollbackNotPermitted",
    "RollbackPolicy",
    "StepReversibility",
]
