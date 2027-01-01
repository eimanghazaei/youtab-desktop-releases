"""Errors raised under ``app.cognitive.planning``."""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitivePlanningError(CognitiveError):
    error_code: str = "cognitive_planning_error"


class PlanInvalid(CognitivePlanningError):
    """Raised when a :class:`Plan` violates its structural invariants
    (e.g. cycle in step dependencies, irreversible step in a
    reversible-only chain, dependency on a step not in the plan)."""

    error_code: str = "cognitive_plan_invalid"
    http_status: int | None = 422


class PlanStepDependencyCycle(CognitivePlanningError):
    error_code: str = "cognitive_plan_step_dependency_cycle"
    http_status: int | None = 422


class PlanCheckpointStale(CognitivePlanningError):
    """Raised when a checkpoint reference is older than the plan's
    latest revision (e.g. plan was edited after the checkpoint was
    captured)."""

    error_code: str = "cognitive_plan_checkpoint_stale"
    http_status: int | None = 409


class RollbackNotPermitted(CognitivePlanningError):
    """Raised when a rollback policy refuses an attempted rollback
    (irreversible step + no degradation strategy supplied)."""

    error_code: str = "cognitive_rollback_not_permitted"
    http_status: int | None = 409


__all__ = [
    "CognitivePlanningError",
    "PlanCheckpointStale",
    "PlanInvalid",
    "PlanStepDependencyCycle",
    "RollbackNotPermitted",
]
