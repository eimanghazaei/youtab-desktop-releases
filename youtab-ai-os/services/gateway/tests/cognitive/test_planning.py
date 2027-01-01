"""Tests for ``app.cognitive.planning``."""

from __future__ import annotations

import pytest

from app.cognitive.contracts_test_helpers import (
    assert_protocol_conforms,
    phase_pointer_raises,
    scope_for_tenant,
)
from app.cognitive.planning import (
    CheckpointReasoner,
    DefaultCheckpointReasoner,
    DefaultDegradationStrategy,
    DefaultPlanRepresentation,
    DefaultPlanStepDependencyResolver,
    DefaultRollbackPolicy,
    DegradationStrategy,
    Plan,
    PlanCheckpoint,
    PlanDependency,
    PlanFailure,
    PlanRepresentation,
    PlanStatus,
    PlanStep,
    PlanStepDependencyResolver,
    PlanStepStatus,
    RollbackPolicy,
    StepReversibility,
)


SCOPE = scope_for_tenant("tenant_a")


def _step(step_id: str, **kwargs) -> PlanStep:
    return PlanStep(
        step_id=step_id,
        description=f"step {step_id}",
        action_kind="code_edit",
        **kwargs,
    )


def _plan() -> Plan:
    return Plan(
        plan_id="plan_1",
        tenant_id="tenant_a",
        goal_summary="ship the feature",
        steps=(_step("s_1"), _step("s_2")),
        dependencies=(PlanDependency(from_step_id="s_1", to_step_id="s_2"),),
    )


# ---------------------------------------------------------------------------
# Protocol conformance.
# ---------------------------------------------------------------------------


def test_plan_representation_conforms():
    assert_protocol_conforms(DefaultPlanRepresentation(), PlanRepresentation)


def test_dependency_resolver_conforms():
    assert_protocol_conforms(DefaultPlanStepDependencyResolver(), PlanStepDependencyResolver)


def test_checkpoint_reasoner_conforms():
    assert_protocol_conforms(DefaultCheckpointReasoner(), CheckpointReasoner)


def test_rollback_policy_conforms():
    assert_protocol_conforms(DefaultRollbackPolicy(), RollbackPolicy)


def test_degradation_strategy_conforms():
    assert_protocol_conforms(DefaultDegradationStrategy(), DegradationStrategy)


# ---------------------------------------------------------------------------
# Phase-pointer raises.
# ---------------------------------------------------------------------------


def test_plan_representation_phase_pointers():
    r = DefaultPlanRepresentation()
    phase_pointer_raises(lambda: r.create_plan(_plan(), SCOPE), phase="6.4")
    phase_pointer_raises(lambda: r.get_plan("p_1", SCOPE), phase="6.4")
    phase_pointer_raises(lambda: r.update_step("p_1", _step("s_1"), SCOPE), phase="6.4")


def test_dependency_resolver_phase_pointers():
    r = DefaultPlanStepDependencyResolver()
    phase_pointer_raises(lambda: r.topological_order(_plan(), SCOPE), phase="6.4")
    phase_pointer_raises(lambda: r.ready_steps(_plan(), (), SCOPE), phase="6.4")
    phase_pointer_raises(lambda: r.detect_cycles(_plan(), SCOPE), phase="6.4")


def test_rollback_policy_phase_pointers_are_6_7():
    """RollbackPolicy wires with the approval workflow (Phase 6.7),
    not the general 6.4 wiring phase."""
    p = DefaultRollbackPolicy()
    phase_pointer_raises(lambda: p.can_rollback_step("p_1", "s_1", SCOPE), phase="6.7")
    phase_pointer_raises(lambda: p.rollback_plan_chain("p_1", SCOPE), phase="6.7")


def test_degradation_strategy_phase_pointer():
    s = DefaultDegradationStrategy()
    failure = PlanFailure(
        plan_id="p_1",
        failing_step_id="s_1",
        failure_kind="precondition_unmet",
        rationale="dep not satisfied",
    )
    phase_pointer_raises(
        lambda: s.propose_alternatives("p_1", failure, SCOPE),
        phase="6.4",
    )


# ---------------------------------------------------------------------------
# Shape validation — 3-tier StepReversibility + plan status enum.
# ---------------------------------------------------------------------------


def test_three_reversibility_classes():
    for rev in (
        StepReversibility.REVERSIBLE,
        StepReversibility.IRREVERSIBLE,
        StepReversibility.COMPENSATABLE,
    ):
        step = _step("s_x", reversibility=rev)
        assert step.reversibility == rev


def test_plan_status_enum_complete():
    """Plan status enum covers the full lifecycle."""
    expected = {
        "draft",
        "submitted",
        "executing",
        "paused",
        "completed",
        "failed",
        "rolled_back",
        "stalled",
    }
    actual = {s.value for s in PlanStatus}
    assert expected == actual


def test_step_status_includes_awaiting_approval():
    """Irreversible steps gate via AWAITING_APPROVAL — Phase 6.7
    approval workflow consumes this status."""
    assert PlanStepStatus.AWAITING_APPROVAL.value == "awaiting_approval"


def test_plan_dependency_is_directed():
    """PlanDependency is directional: from → to."""
    dep = PlanDependency(from_step_id="s_1", to_step_id="s_2")
    assert dep.from_step_id == "s_1"
    assert dep.to_step_id == "s_2"


def test_plan_checkpoint_carries_revision():
    """Checkpoints reference plan_revision so stale-checkpoint
    detection works."""
    cp = (
        PlanCheckpoint(
            checkpoint_id="cp_1",
            plan_id="p_1",
            plan_revision=2,
            current_step="execute",
        )
        if False
        else PlanCheckpoint(
            checkpoint_id="cp_1",
            plan_id="p_1",
            plan_revision=2,
            completed_step_ids=("s_1",),
            in_flight_step_ids=("s_2",),
        )
    )
    assert cp.plan_revision == 2
    assert "s_1" in cp.completed_step_ids
