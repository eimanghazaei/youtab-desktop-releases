"""Planning protocols — Phase 6.0.8 skeleton.

Five protocols implementing :doc:`COGNITION_DIRECTION` §3.8's
deliberative-planning commitment:

* :class:`PlanRepresentation` — read / write the plan DAG.
* :class:`PlanStepDependencyResolver` — topological order + readiness.
* :class:`CheckpointReasoner` — answer "where are we now?".
* :class:`RollbackPolicy` — refuse / permit / require-approval for
  rollback attempts.
* :class:`DegradationStrategy` — on observed failure, propose
  alternative paths.

All skeleton-only. Phase 6.4 (cognitive loop substrate) + Phase 6.7
(approval workflow) wire the production implementations.
"""
from __future__ import annotations

from typing import Protocol

from app.cognitive.planning.models import (
    Plan,
    PlanCheckpoint,
    PlanFailure,
    PlanStep,
)
from app.cognitive.protocols.errors import NotImplementedYet
from app.cognitive.protocols.tenant_scope import TenantScope


class PlanRepresentation(Protocol):
    def create_plan(self, plan: Plan, scope: TenantScope) -> None: ...
    def get_plan(self, plan_id: str, scope: TenantScope) -> Plan | None: ...
    def update_step(
        self, plan_id: str, step: PlanStep, scope: TenantScope
    ) -> None: ...


class PlanStepDependencyResolver(Protocol):
    def topological_order(
        self, plan: Plan, scope: TenantScope
    ) -> list[str]: ...
    def ready_steps(
        self, plan: Plan, completed_step_ids: tuple[str, ...], scope: TenantScope
    ) -> list[str]: ...
    def detect_cycles(self, plan: Plan, scope: TenantScope) -> list[list[str]]: ...


class CheckpointReasoner(Protocol):
    def capture_checkpoint(
        self, plan_id: str, scope: TenantScope
    ) -> PlanCheckpoint: ...
    def replay_from_checkpoint(
        self,
        checkpoint: PlanCheckpoint,
        scope: TenantScope,
    ) -> Plan: ...


class RollbackPolicy(Protocol):
    def can_rollback_step(
        self, plan_id: str, step_id: str, scope: TenantScope
    ) -> bool: ...
    def rollback_plan_chain(
        self,
        plan_id: str,
        scope: TenantScope,
        *,
        through_step_id: str | None = None,
    ) -> Plan: ...


class DegradationStrategy(Protocol):
    """Per :doc:`COGNITION_DIRECTION` §3.8: when a step fails, the
    platform proposes alternatives, surfaces the human-approval gate,
    or marks the plan stalled with a clear blocker."""

    def propose_alternatives(
        self,
        plan_id: str,
        failure: PlanFailure,
        scope: TenantScope,
    ) -> list[PlanStep]: ...


# ---------------------------------------------------------------------------
# Defaults.
# ---------------------------------------------------------------------------


_PHASE = "6.4"


class DefaultPlanRepresentation:
    def create_plan(self, plan, scope):
        raise NotImplementedYet(
            "PlanRepresentation.create_plan", phase=_PHASE
        )

    def get_plan(self, plan_id, scope):
        raise NotImplementedYet(
            "PlanRepresentation.get_plan", phase=_PHASE
        )

    def update_step(self, plan_id, step, scope):
        raise NotImplementedYet(
            "PlanRepresentation.update_step", phase=_PHASE
        )


class DefaultPlanStepDependencyResolver:
    def topological_order(self, plan, scope):
        raise NotImplementedYet(
            "PlanStepDependencyResolver.topological_order", phase=_PHASE
        )

    def ready_steps(self, plan, completed_step_ids, scope):
        raise NotImplementedYet(
            "PlanStepDependencyResolver.ready_steps", phase=_PHASE
        )

    def detect_cycles(self, plan, scope):
        raise NotImplementedYet(
            "PlanStepDependencyResolver.detect_cycles", phase=_PHASE
        )


class DefaultCheckpointReasoner:
    def capture_checkpoint(self, plan_id, scope):
        raise NotImplementedYet(
            "CheckpointReasoner.capture_checkpoint", phase=_PHASE
        )

    def replay_from_checkpoint(self, checkpoint, scope):
        raise NotImplementedYet(
            "CheckpointReasoner.replay_from_checkpoint", phase=_PHASE
        )


class DefaultRollbackPolicy:
    def can_rollback_step(self, plan_id, step_id, scope):
        raise NotImplementedYet(
            "RollbackPolicy.can_rollback_step", phase="6.7"
        )

    def rollback_plan_chain(self, plan_id, scope, *, through_step_id=None):
        raise NotImplementedYet(
            "RollbackPolicy.rollback_plan_chain", phase="6.7"
        )


class DefaultDegradationStrategy:
    def propose_alternatives(self, plan_id, failure, scope):
        raise NotImplementedYet(
            "DegradationStrategy.propose_alternatives", phase=_PHASE
        )


__all__ = [
    "CheckpointReasoner",
    "DefaultCheckpointReasoner",
    "DefaultDegradationStrategy",
    "DefaultPlanRepresentation",
    "DefaultPlanStepDependencyResolver",
    "DefaultRollbackPolicy",
    "DegradationStrategy",
    "PlanRepresentation",
    "PlanStepDependencyResolver",
    "RollbackPolicy",
]
