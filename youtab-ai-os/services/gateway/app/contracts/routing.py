"""Governed L0-L5 routing contract and deterministic decision trace.

The selector in this module chooses the cheapest sufficient execution level;
it does not choose a model, provider, commercial package, or release.  Those
axes remain orthogonal by construction.  A budget or entitlement shortfall
blocks the request instead of silently lowering a constitutional or safety
floor.

Human-maintainer note: this is a policy contract, not a production execution
ingress.  P1-S5 owns the later Model Gateway boundary, so no provider SDK, model
call, network access, persistence, or side effect belongs here.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExecutionLevel(StrEnum):
    """Internal amount and type of governed work, ordered L0 through L5."""

    L0 = "L0"
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L4 = "L4"
    L5 = "L5"

    @property
    def rank(self) -> int:
        """Return the numeric rank without exposing pricing or provider identity."""

        return int(self.value[1:])

    @classmethod
    def from_rank(cls, rank: int) -> Self:
        """Create a level from a validated rank."""

        if rank not in range(6):
            raise ValueError("execution level rank must be between 0 and 5")
        return cls(f"L{rank}")


class RiskClass(StrEnum):
    """Potential harm and irreversibility; deliberately separate from level."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class EvidenceBurden(StrEnum):
    """Strength of proof required by the request."""

    BASIC = "basic"
    CITED = "cited"
    VERIFIED = "verified"
    HIGH_ASSURANCE = "high_assurance"
    CERTIFIED = "certified"


class EffectClass(StrEnum):
    """External-effect posture used to enforce authorization boundaries."""

    NONE = "none"
    READ_ONLY = "read_only"
    REVERSIBLE = "reversible"
    IRREVERSIBLE = "irreversible"
    CRITICAL = "critical"


class InputModality(StrEnum):
    """Logical input modality; physical model/runtime identity stays elsewhere."""

    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    DOCUMENT = "document"
    STRUCTURED_DATA = "structured_data"


class TransitionKind(StrEnum):
    """How a selected level relates to the previous governed decision."""

    INITIAL = "initial"
    STAY = "stay"
    ESCALATE = "escalate"
    DEESCALATE = "deescalate"
    BLOCK = "block"


class SelectionStatus(StrEnum):
    """Whether routing may continue past the level-selection boundary."""

    SELECTED = "selected"
    BLOCKED = "blocked"


class ReasonCode(StrEnum):
    """Stable reasons preserved in traces and deterministic smoke evidence."""

    CHEAPEST_SUFFICIENT = "cheapest_sufficient"
    RETRIEVAL_OR_CONNECTED_CONTEXT = "retrieval_or_connected_context"
    ADVANCED_REASONING_OR_TOOLS = "advanced_reasoning_or_tools"
    AGENT_OR_WORKFLOW = "agent_or_workflow"
    HIGH_ASSURANCE_REQUIRED = "high_assurance_required"
    FRONTIER_OR_CRITICAL = "frontier_or_critical"
    CONSTITUTIONAL_FLOOR = "constitutional_floor"
    ESCALATED_FROM_PREVIOUS = "escalated_from_previous"
    DEESCALATED_NO_JUSTIFIED_VALUE = "deescalated_no_justified_value"
    SAFETY_FLOOR_PRESERVED = "safety_floor_preserved"
    USER_HINT_NOT_AUTHORITY = "user_hint_not_authority"
    ENTITLEMENT_INSUFFICIENT = "entitlement_insufficient"
    BUDGET_INSUFFICIENT = "budget_insufficient"
    LATENCY_BUDGET_EXCEEDED = "latency_budget_exceeded"
    CONNECTIVITY_POLICY_CONFLICT = "connectivity_policy_conflict"
    MULTIMODAL_PROCESSING = "multimodal_processing"
    HUMAN_AUTHORIZATION_REQUIRED = "human_authorization_required"
    EXTERNAL_SAFETY_SYSTEM_REQUIRED = "external_safety_system_required"


class RoutingSignals(BaseModel):
    """Provider-neutral inputs used to establish the minimum safe level."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_kind: str = Field(min_length=1, max_length=64)
    complexity: float = Field(default=0.0, ge=0.0, le=1.0)
    uncertainty: float = Field(default=0.0, ge=0.0, le=1.0)
    risk: RiskClass = RiskClass.LOW
    evidence_burden: EvidenceBurden = EvidenceBurden.BASIC
    effect: EffectClass = EffectClass.NONE
    modalities: tuple[InputModality, ...] = (InputModality.TEXT,)

    requires_retrieval: bool = False
    requires_connected_context: bool = False
    requires_tools: bool = False
    requires_structured_planning: bool = False
    requires_agent: bool = False
    requires_workflow: bool = False
    requires_independent_verification: bool = False
    requires_multi_engine_synthesis: bool = False
    requires_scientific_solver: bool = False
    requires_frontier_or_certified_runtime: bool = False

    privacy_sensitive: bool = False
    offline_required: bool = False
    no_external_egress: bool = False
    requires_external_connectivity: bool = False

    estimated_cost_minor_units: int = Field(default=0, ge=0)
    cost_cap_minor_units: int | None = Field(default=None, ge=0)
    latency_budget_ms: int | None = Field(default=None, ge=1)
    estimated_latency_ms: int | None = Field(default=None, ge=0)
    max_entitled_level: ExecutionLevel = ExecutionLevel.L5
    constitutional_minimum_level: ExecutionLevel = ExecutionLevel.L0

    human_authorization_ref: str | None = Field(default=None, max_length=256)
    external_safety_system_ref: str | None = Field(default=None, max_length=256)
    requested_level_hint: ExecutionLevel | None = None

    @model_validator(mode="after")
    def validate_cross_field_safety(self) -> Self:
        """Reject internally contradictory signals before policy evaluation."""

        if not self.modalities:
            raise ValueError("modalities must contain at least one logical modality")
        if len(self.modalities) != len(set(self.modalities)):
            raise ValueError("modalities must be unique")
        # Connectivity contradictions remain valid inputs so the selector can
        # emit a governed BLOCK trace instead of losing the conflict evidence.
        return self


class LevelSelectionPolicy(BaseModel):
    """Bounded policy knobs; none may weaken constitutional requirements."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    advanced_reasoning_complexity_threshold: float = Field(default=0.55, ge=0, le=1)
    advanced_reasoning_uncertainty_threshold: float = Field(default=0.55, ge=0, le=1)


class RoutingTrace(BaseModel):
    """Deterministic, provider-free reconstruction record for one decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default="1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    decision_id: str = Field(min_length=64, max_length=64)
    inputs_sha256: str = Field(min_length=64, max_length=64)
    status: SelectionStatus
    required_floor: ExecutionLevel
    selected_level: ExecutionLevel | None
    previous_level: ExecutionLevel | None
    transition: TransitionKind
    reasons: tuple[ReasonCode, ...] = Field(min_length=1)


class LevelSelectionDecision(BaseModel):
    """Level result plus the complete trace needed by later gates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: SelectionStatus
    selected_level: ExecutionLevel | None
    required_floor: ExecutionLevel
    transition: TransitionKind
    reasons: tuple[ReasonCode, ...] = Field(min_length=1)
    trace: RoutingTrace

    @model_validator(mode="after")
    def validate_status_shape(self) -> Self:
        """Prevent ambiguous results that could be interpreted as permission."""

        if self.status is SelectionStatus.BLOCKED and self.selected_level is not None:
            raise ValueError("blocked decision cannot carry selected_level")
        if self.status is SelectionStatus.SELECTED and self.selected_level is None:
            raise ValueError("selected decision requires selected_level")
        return self


def _max_level(current: ExecutionLevel, candidate: ExecutionLevel) -> ExecutionLevel:
    """Return the stricter of two minimum execution levels."""

    return candidate if candidate.rank > current.rank else current


def _required_floor(
    signals: RoutingSignals,
    policy: LevelSelectionPolicy,
) -> tuple[ExecutionLevel, list[ReasonCode]]:
    """Compute the cheapest sufficient floor from additive requirements."""

    floor = ExecutionLevel.L0
    reasons: list[ReasonCode] = [ReasonCode.CHEAPEST_SUFFICIENT]

    if (
        signals.requires_retrieval
        or signals.requires_connected_context
        or signals.effect is EffectClass.READ_ONLY
        or signals.evidence_burden is EvidenceBurden.CITED
    ):
        floor = _max_level(floor, ExecutionLevel.L1)
        reasons.append(ReasonCode.RETRIEVAL_OR_CONNECTED_CONTEXT)

    if (
        signals.requires_tools
        or signals.requires_structured_planning
        or signals.complexity >= policy.advanced_reasoning_complexity_threshold
        or signals.uncertainty >= policy.advanced_reasoning_uncertainty_threshold
        or signals.evidence_burden is EvidenceBurden.VERIFIED
        or signals.risk is RiskClass.MODERATE
        or any(modality is not InputModality.TEXT for modality in signals.modalities)
    ):
        floor = _max_level(floor, ExecutionLevel.L2)
        reasons.append(ReasonCode.ADVANCED_REASONING_OR_TOOLS)
        if any(modality is not InputModality.TEXT for modality in signals.modalities):
            reasons.append(ReasonCode.MULTIMODAL_PROCESSING)

    if (
        signals.requires_agent
        or signals.requires_workflow
        or signals.effect is EffectClass.REVERSIBLE
    ):
        floor = _max_level(floor, ExecutionLevel.L3)
        reasons.append(ReasonCode.AGENT_OR_WORKFLOW)

    if (
        signals.risk is RiskClass.HIGH
        or signals.requires_independent_verification
        or signals.requires_multi_engine_synthesis
        or signals.requires_scientific_solver
        or signals.evidence_burden is EvidenceBurden.HIGH_ASSURANCE
        or signals.effect is EffectClass.IRREVERSIBLE
    ):
        floor = _max_level(floor, ExecutionLevel.L4)
        reasons.append(ReasonCode.HIGH_ASSURANCE_REQUIRED)

    if (
        signals.risk is RiskClass.CRITICAL
        or signals.requires_frontier_or_certified_runtime
        or signals.evidence_burden is EvidenceBurden.CERTIFIED
        or signals.effect is EffectClass.CRITICAL
    ):
        floor = _max_level(floor, ExecutionLevel.L5)
        reasons.append(ReasonCode.FRONTIER_OR_CRITICAL)

    if signals.constitutional_minimum_level.rank > floor.rank:
        floor = signals.constitutional_minimum_level
        reasons.append(ReasonCode.CONSTITUTIONAL_FLOOR)

    return floor, list(dict.fromkeys(reasons))


def _canonical_inputs(
    signals: RoutingSignals,
    policy: LevelSelectionPolicy,
    previous_level: ExecutionLevel | None,
) -> bytes:
    """Serialize decision inputs exactly once for trace and evidence hashes."""

    value = {
        "signals": signals.model_dump(mode="json"),
        "policy": policy.model_dump(mode="json"),
        "previous_level": previous_level.value if previous_level else None,
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _transition(
    previous_level: ExecutionLevel | None,
    selected_level: ExecutionLevel,
) -> TransitionKind:
    """Classify the selected change without treating it as an execution action."""

    if previous_level is None:
        return TransitionKind.INITIAL
    if selected_level.rank > previous_level.rank:
        return TransitionKind.ESCALATE
    if selected_level.rank < previous_level.rank:
        return TransitionKind.DEESCALATE
    return TransitionKind.STAY


def select_execution_level(
    signals: RoutingSignals,
    *,
    policy: LevelSelectionPolicy | None = None,
    previous_level: ExecutionLevel | None = None,
) -> LevelSelectionDecision:
    """Select a governed level or return a fail-closed blocking decision."""

    applied_policy = policy or LevelSelectionPolicy()
    required_floor, reasons = _required_floor(signals, applied_policy)
    block_reasons: list[ReasonCode] = []

    if (
        signals.offline_required or signals.no_external_egress
    ) and signals.requires_external_connectivity:
        block_reasons.append(ReasonCode.CONNECTIVITY_POLICY_CONFLICT)
    if signals.cost_cap_minor_units is not None and (
        signals.estimated_cost_minor_units > signals.cost_cap_minor_units
    ):
        block_reasons.append(ReasonCode.BUDGET_INSUFFICIENT)
    if (
        signals.latency_budget_ms is not None
        and signals.estimated_latency_ms is not None
        and signals.estimated_latency_ms > signals.latency_budget_ms
    ):
        block_reasons.append(ReasonCode.LATENCY_BUDGET_EXCEEDED)
    if signals.max_entitled_level.rank < required_floor.rank:
        block_reasons.append(ReasonCode.ENTITLEMENT_INSUFFICIENT)
    if signals.effect in {EffectClass.IRREVERSIBLE, EffectClass.CRITICAL}:
        if signals.human_authorization_ref is None:
            block_reasons.append(ReasonCode.HUMAN_AUTHORIZATION_REQUIRED)
        if signals.external_safety_system_ref is None:
            block_reasons.append(ReasonCode.EXTERNAL_SAFETY_SYSTEM_REQUIRED)

    if signals.requested_level_hint is not None:
        # A user hint is trace evidence, not routing authority.  This prevents a
        # request for "maximum power" from manufacturing an L5 justification.
        reasons.append(ReasonCode.USER_HINT_NOT_AUTHORITY)

    payload = _canonical_inputs(signals, applied_policy, previous_level)
    inputs_sha = hashlib.sha256(payload).hexdigest()

    if block_reasons:
        all_reasons = tuple(dict.fromkeys((*reasons, *block_reasons)))
        trace_seed = inputs_sha + "|blocked|" + "|".join(item.value for item in all_reasons)
        decision_id = hashlib.sha256(trace_seed.encode("utf-8")).hexdigest()
        trace = RoutingTrace(
            decision_id=decision_id,
            inputs_sha256=inputs_sha,
            status=SelectionStatus.BLOCKED,
            required_floor=required_floor,
            selected_level=None,
            previous_level=previous_level,
            transition=TransitionKind.BLOCK,
            reasons=all_reasons,
        )
        return LevelSelectionDecision(
            status=SelectionStatus.BLOCKED,
            selected_level=None,
            required_floor=required_floor,
            transition=TransitionKind.BLOCK,
            reasons=all_reasons,
            trace=trace,
        )

    selected = required_floor
    transition = _transition(previous_level, selected)
    if transition is TransitionKind.ESCALATE:
        reasons.append(ReasonCode.ESCALATED_FROM_PREVIOUS)
    elif transition is TransitionKind.DEESCALATE:
        reasons.append(ReasonCode.DEESCALATED_NO_JUSTIFIED_VALUE)
    elif previous_level is not None and previous_level.rank == required_floor.rank:
        reasons.append(ReasonCode.SAFETY_FLOOR_PRESERVED)

    all_reasons = tuple(dict.fromkeys(reasons))
    trace_seed = inputs_sha + f"|{selected.value}|" + "|".join(item.value for item in all_reasons)
    decision_id = hashlib.sha256(trace_seed.encode("utf-8")).hexdigest()
    trace = RoutingTrace(
        decision_id=decision_id,
        inputs_sha256=inputs_sha,
        status=SelectionStatus.SELECTED,
        required_floor=required_floor,
        selected_level=selected,
        previous_level=previous_level,
        transition=transition,
        reasons=all_reasons,
    )
    return LevelSelectionDecision(
        status=SelectionStatus.SELECTED,
        selected_level=selected,
        required_floor=required_floor,
        transition=transition,
        reasons=all_reasons,
        trace=trace,
    )


__all__ = [
    "EffectClass",
    "EvidenceBurden",
    "ExecutionLevel",
    "InputModality",
    "LevelSelectionDecision",
    "LevelSelectionPolicy",
    "ReasonCode",
    "RiskClass",
    "RoutingSignals",
    "RoutingTrace",
    "SelectionStatus",
    "TransitionKind",
    "select_execution_level",
]
