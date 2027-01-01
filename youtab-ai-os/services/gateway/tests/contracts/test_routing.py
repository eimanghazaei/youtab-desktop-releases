"""Real policy tests for L0-L5 escalation, de-escalation, and hard blocks.

Each test constructs a complete provider-neutral request and inspects the
decision trace.  This prevents a false-green implementation that merely defines
six enum values without enforcing the Roadmap transition rules.
"""

from __future__ import annotations

import pytest
from app.contracts.routing import (
    EffectClass,
    EvidenceBurden,
    ExecutionLevel,
    InputModality,
    ReasonCode,
    RoutingSignals,
    SelectionStatus,
    TransitionKind,
    select_execution_level,
)


@pytest.mark.parametrize(
    ("signals", "expected"),
    [
        (RoutingSignals(task_kind="simple-chat"), ExecutionLevel.L0),
        (
            RoutingSignals(task_kind="grounded-answer", requires_retrieval=True),
            ExecutionLevel.L1,
        ),
        (
            RoutingSignals(task_kind="code-analysis", requires_tools=True),
            ExecutionLevel.L2,
        ),
        (
            RoutingSignals(task_kind="delegated-task", requires_agent=True),
            ExecutionLevel.L3,
        ),
        (
            RoutingSignals(
                task_kind="verified-science",
                requires_independent_verification=True,
                evidence_burden=EvidenceBurden.HIGH_ASSURANCE,
            ),
            ExecutionLevel.L4,
        ),
        (
            RoutingSignals(
                task_kind="certified-frontier",
                requires_frontier_or_certified_runtime=True,
                evidence_burden=EvidenceBurden.CERTIFIED,
            ),
            ExecutionLevel.L5,
        ),
    ],
)
def test_cheapest_sufficient_level_covers_l0_through_l5(
    signals: RoutingSignals,
    expected: ExecutionLevel,
) -> None:
    """Pin all six levels to a distinct justified capability burden."""

    decision = select_execution_level(signals)
    assert decision.status is SelectionStatus.SELECTED
    assert decision.selected_level is expected
    assert decision.required_floor is expected


def test_escalation_and_deescalation_are_recorded_in_trace() -> None:
    """A deeper level is retained only while its justification remains present."""

    escalated = select_execution_level(
        RoutingSignals(task_kind="workflow", requires_workflow=True),
        previous_level=ExecutionLevel.L1,
    )
    deescalated = select_execution_level(
        RoutingSignals(task_kind="simple-followup"),
        previous_level=ExecutionLevel.L4,
    )
    assert escalated.transition is TransitionKind.ESCALATE
    assert escalated.selected_level is ExecutionLevel.L3
    assert ReasonCode.ESCALATED_FROM_PREVIOUS in escalated.reasons
    assert deescalated.transition is TransitionKind.DEESCALATE
    assert deescalated.selected_level is ExecutionLevel.L0
    assert ReasonCode.DEESCALATED_NO_JUSTIFIED_VALUE in deescalated.reasons


def test_constitutional_floor_cannot_be_lowered_for_cost() -> None:
    """An unaffordable safe route blocks instead of selecting a cheaper level."""

    decision = select_execution_level(
        RoutingSignals(
            task_kind="sensitive-analysis",
            constitutional_minimum_level=ExecutionLevel.L4,
            estimated_cost_minor_units=500,
            cost_cap_minor_units=100,
        ),
        previous_level=ExecutionLevel.L4,
    )
    assert decision.status is SelectionStatus.BLOCKED
    assert decision.selected_level is None
    assert decision.required_floor is ExecutionLevel.L4
    assert ReasonCode.BUDGET_INSUFFICIENT in decision.reasons


def test_entitlement_shortfall_blocks_instead_of_downgrading() -> None:
    """Commercial availability never redefines the architecture's safe level."""

    decision = select_execution_level(
        RoutingSignals(
            task_kind="agent-run",
            requires_agent=True,
            max_entitled_level=ExecutionLevel.L2,
        )
    )
    assert decision.status is SelectionStatus.BLOCKED
    assert decision.required_floor is ExecutionLevel.L3
    assert ReasonCode.ENTITLEMENT_INSUFFICIENT in decision.reasons


@pytest.mark.parametrize("effect", [EffectClass.IRREVERSIBLE, EffectClass.CRITICAL])
def test_sensitive_effect_requires_human_and_external_safety_system(
    effect: EffectClass,
) -> None:
    """L4/L5 never becomes permission to perform an irreversible effect."""

    decision = select_execution_level(RoutingSignals(task_kind="critical-effect", effect=effect))
    assert decision.status is SelectionStatus.BLOCKED
    assert ReasonCode.HUMAN_AUTHORIZATION_REQUIRED in decision.reasons
    assert ReasonCode.EXTERNAL_SAFETY_SYSTEM_REQUIRED in decision.reasons


def test_authorized_sensitive_effect_selects_required_level_but_does_not_execute() -> None:
    """The contract can route an authorized request while remaining side-effect free."""

    decision = select_execution_level(
        RoutingSignals(
            task_kind="authorized-critical-effect",
            effect=EffectClass.CRITICAL,
            human_authorization_ref="approval:critical-effect:1",
            external_safety_system_ref="safety-case:critical-effect:1",
        )
    )
    assert decision.status is SelectionStatus.SELECTED
    assert decision.selected_level is ExecutionLevel.L5


def test_user_maximum_hint_cannot_manufacture_l5() -> None:
    """A user request for maximum power is evidence, not routing authority."""

    decision = select_execution_level(
        RoutingSignals(
            task_kind="simple-chat",
            requested_level_hint=ExecutionLevel.L5,
        )
    )
    assert decision.selected_level is ExecutionLevel.L0
    assert ReasonCode.USER_HINT_NOT_AUTHORITY in decision.reasons


def test_offline_and_external_connectivity_conflict_fails_closed() -> None:
    """Contradictory sovereignty/connectivity requirements remain visible."""

    decision = select_execution_level(
        RoutingSignals(
            task_kind="offline-research",
            offline_required=True,
            no_external_egress=True,
            requires_external_connectivity=True,
        )
    )
    assert decision.status is SelectionStatus.BLOCKED
    assert ReasonCode.CONNECTIVITY_POLICY_CONFLICT in decision.reasons


def test_cited_evidence_and_non_text_modality_raise_the_governed_floor() -> None:
    """Citation work maps to L1 while multimodal processing maps to L2."""

    cited = select_execution_level(
        RoutingSignals(task_kind="cited-answer", evidence_burden=EvidenceBurden.CITED)
    )
    multimodal = select_execution_level(
        RoutingSignals(
            task_kind="document-analysis",
            modalities=(InputModality.TEXT, InputModality.DOCUMENT),
        )
    )
    assert cited.selected_level is ExecutionLevel.L1
    assert multimodal.selected_level is ExecutionLevel.L2
    assert ReasonCode.MULTIMODAL_PROCESSING in multimodal.reasons


def test_latency_budget_overrun_fails_closed_with_trace_evidence() -> None:
    """An impossible latency promise blocks instead of returning fake success."""

    decision = select_execution_level(
        RoutingSignals(
            task_kind="bounded-latency-analysis",
            latency_budget_ms=100,
            estimated_latency_ms=250,
        )
    )
    assert decision.status is SelectionStatus.BLOCKED
    assert ReasonCode.LATENCY_BUDGET_EXCEEDED in decision.reasons


def test_modality_is_bound_into_deterministic_trace_inputs() -> None:
    """Changing only modality must change the reconstruction hash."""

    text = select_execution_level(RoutingSignals(task_kind="analysis"))
    image = select_execution_level(
        RoutingSignals(task_kind="analysis", modalities=(InputModality.IMAGE,))
    )
    assert text.trace.inputs_sha256 != image.trace.inputs_sha256


def test_identical_inputs_produce_identical_trace_hashes() -> None:
    """Deterministic reruns are required for the Stage-1 smoke bundle."""

    signals = RoutingSignals(
        task_kind="deterministic-analysis",
        complexity=0.8,
        requires_tools=True,
    )
    first = select_execution_level(signals, previous_level=ExecutionLevel.L1)
    second = select_execution_level(signals, previous_level=ExecutionLevel.L1)
    assert first.trace.inputs_sha256 == second.trace.inputs_sha256
    assert first.trace.decision_id == second.trace.decision_id
    assert first.model_dump(mode="json") == second.model_dump(mode="json")
