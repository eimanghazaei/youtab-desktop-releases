"""Deterministic, fail-closed verification for :mod:`app.agents.goal_contracts`.

The verifier consumes typed scalar observations only.  It does not execute code,
regular expressions, callbacks, model output, or provider assertions.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from app.agents.goal_contracts import (
    BooleanPostcondition,
    BoundedObservationText,
    ExactPostcondition,
    GoalContract,
    Identifier,
    NumericBoundedPostcondition,
    Postcondition,
)
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

EvidenceId = Annotated[
    str,
    StringConstraints(
        min_length=16,
        max_length=128,
        pattern=r"^[a-z0-9][a-z0-9._:-]*$",
        strip_whitespace=True,
    ),
]


class StrictVerificationModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class GoalVerificationStatus(StrEnum):
    CONTINUE = "continue"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


class VerificationReason(StrEnum):
    VERIFIED = "verified"
    CANCELLED = "cancelled"
    TIME_BUDGET_EXHAUSTED = "time_budget_exhausted"
    EXECUTION_BUDGET_EXHAUSTED = "execution_budget_exhausted"
    MISSING_REQUIRED_EVIDENCE = "missing_required_evidence"
    FAILURE_POSTCONDITION_MET = "failure_postcondition_met"
    SUCCESS_POSTCONDITION_NOT_MET = "success_postcondition_not_met"
    UNKNOWN_CRITERION = "unknown_criterion"
    EVIDENCE_BINDING_MISMATCH = "evidence_binding_mismatch"
    UNTRUSTED_VERIFIER = "untrusted_verifier"
    STALE_EVIDENCE = "stale_evidence"
    FUTURE_EVIDENCE = "future_evidence"
    REPLAYED_EVIDENCE = "replayed_evidence"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"
    OBSERVATION_TYPE_MISMATCH = "observation_type_mismatch"
    EXECUTION_EXCEPTION = "execution_exception"
    IDEMPOTENT_REPLAY = "idempotent_replay"
    CONTINUATION_QUEUED = "continuation_queued"


class VerificationEvidence(StrictVerificationModel):
    """Payload-free observation signed/provenanced by a trusted verifier seam."""

    schema_version: Literal["1.0"] = "1.0"
    evidence_id: EvidenceId
    tenant_id: Identifier
    user_id: Identifier
    run_id: Identifier
    goal_id: Identifier
    attempt: int = Field(ge=1, le=100_000)
    criterion_id: Identifier
    verifier_id: Identifier
    verifier_version: Identifier
    policy_version: Identifier
    observed_at: datetime
    valid_until: datetime
    observation: BoundedObservationText | int | bool

    @field_validator("observed_at", "valid_until")
    @classmethod
    def _timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("evidence_timestamp_must_be_timezone_aware")
        return value


class VerificationContext(StrictVerificationModel):
    """Trusted runtime counters; no agent-authored completion state is accepted."""

    run_id: Identifier
    attempt: int = Field(ge=1, le=100_000)
    evaluated_at: datetime
    iterations_used: int = Field(ge=0)
    elapsed_seconds: int = Field(ge=0)
    cost_microunits: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    retries_used: int = Field(ge=0)
    cancellation_requested: bool = False

    @field_validator("evaluated_at")
    @classmethod
    def _timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("verification_timestamp_must_be_timezone_aware")
        return value


class VerificationResult(StrictVerificationModel):
    """Payload-free terminal decision suitable for durable state transitions."""

    schema_version: Literal["1.0"] = "1.0"
    tenant_id: Identifier
    user_id: Identifier
    run_id: Identifier
    goal_id: Identifier
    attempt: int
    verifier_id: Identifier
    verifier_version: Identifier
    policy_version: Identifier
    status: GoalVerificationStatus
    reasons: tuple[VerificationReason, ...] = Field(min_length=1, max_length=32)
    evidence_ids: tuple[EvidenceId, ...] = Field(max_length=256)
    verified_at: datetime

    @field_validator("verified_at")
    @classmethod
    def _timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("verification_timestamp_must_be_timezone_aware")
        return value


def _matches(condition: Postcondition, observation: str | int | bool) -> bool | None:
    """Return ``None`` for a type mismatch, never coerce attacker-controlled data."""

    if isinstance(condition, BooleanPostcondition):
        if type(observation) is not bool:
            return None
        return observation is condition.expected
    if isinstance(condition, NumericBoundedPostcondition):
        if type(observation) is not int:
            return None
        return condition.minimum <= observation <= condition.maximum
    if isinstance(condition, ExactPostcondition):
        if type(observation) is not type(condition.expected):
            return None
        return observation == condition.expected
    return None


def _result(
    contract: GoalContract,
    context: VerificationContext,
    status: GoalVerificationStatus,
    reasons: set[VerificationReason],
    evidence_ids: set[str],
) -> VerificationResult:
    return VerificationResult(
        tenant_id=contract.tenant_id,
        user_id=contract.user_id,
        run_id=context.run_id,
        goal_id=contract.goal_id,
        attempt=context.attempt,
        verifier_id=contract.verifier_policy.verifier_id,
        verifier_version=contract.verifier_policy.verifier_version,
        policy_version=contract.verifier_policy.policy_version,
        status=status,
        reasons=tuple(sorted(reasons, key=str)),
        evidence_ids=tuple(sorted(evidence_ids)),
        verified_at=context.evaluated_at,
    )


def verify_goal(
    contract: GoalContract,
    context: VerificationContext,
    evidence: tuple[VerificationEvidence, ...] = (),
    *,
    consumed_evidence_ids: frozenset[str] = frozenset(),
) -> VerificationResult:
    """Produce one terminal decision; success has exactly one fail-closed path."""

    if context.cancellation_requested:
        return _result(
            contract,
            context,
            GoalVerificationStatus.CANCELLED,
            {VerificationReason.CANCELLED},
            set(),
        )

    policy = contract.execution_policy
    if context.elapsed_seconds > policy.max_elapsed_seconds:
        return _result(
            contract,
            context,
            GoalVerificationStatus.EXPIRED,
            {VerificationReason.TIME_BUDGET_EXHAUSTED},
            set(),
        )
    if (
        context.iterations_used > policy.max_iterations
        or context.cost_microunits > policy.max_cost_microunits
        or context.input_tokens > policy.max_input_tokens
        or context.output_tokens > policy.max_output_tokens
        or context.retries_used > policy.max_retries
    ):
        return _result(
            contract,
            context,
            GoalVerificationStatus.FAILED,
            {VerificationReason.EXECUTION_BUDGET_EXHAUSTED},
            set(),
        )

    conditions = {
        condition.criterion_id: condition
        for condition in (*contract.success_postconditions, *contract.failure_postconditions)
    }
    refusal_reasons: set[VerificationReason] = set()
    seen_ids: set[str] = set()
    observations: dict[str, str | int | bool] = {}
    accepted_ids: set[str] = set()
    verifier = contract.verifier_policy

    for item in evidence:
        if item.evidence_id in seen_ids or item.evidence_id in consumed_evidence_ids:
            refusal_reasons.add(VerificationReason.REPLAYED_EVIDENCE)
        seen_ids.add(item.evidence_id)
        if item.criterion_id not in conditions:
            refusal_reasons.add(VerificationReason.UNKNOWN_CRITERION)
        if (
            item.tenant_id != contract.tenant_id
            or item.user_id != contract.user_id
            or item.run_id != context.run_id
            or item.goal_id != contract.goal_id
            or item.attempt != context.attempt
        ):
            refusal_reasons.add(VerificationReason.EVIDENCE_BINDING_MISMATCH)
        if (
            item.verifier_id != verifier.verifier_id
            or item.verifier_version != verifier.verifier_version
            or item.policy_version != verifier.policy_version
        ):
            refusal_reasons.add(VerificationReason.UNTRUSTED_VERIFIER)
        if item.observed_at > context.evaluated_at:
            refusal_reasons.add(VerificationReason.FUTURE_EVIDENCE)
        age_seconds = (context.evaluated_at - item.observed_at).total_seconds()
        if (
            item.valid_until < context.evaluated_at
            or item.valid_until < item.observed_at
            or age_seconds > verifier.max_evidence_age_seconds
        ):
            refusal_reasons.add(VerificationReason.STALE_EVIDENCE)
        previous = observations.get(item.criterion_id)
        if previous is not None and (
            type(previous) is not type(item.observation) or previous != item.observation
        ):
            refusal_reasons.add(VerificationReason.CONTRADICTORY_EVIDENCE)
        observations[item.criterion_id] = item.observation
        accepted_ids.add(item.evidence_id)

    if refusal_reasons:
        return _result(
            contract,
            context,
            GoalVerificationStatus.BLOCKED,
            refusal_reasons,
            accepted_ids,
        )

    for condition in contract.failure_postconditions:
        if condition.criterion_id not in observations:
            continue
        matched = _matches(condition, observations[condition.criterion_id])
        if matched is None:
            return _result(
                contract,
                context,
                GoalVerificationStatus.BLOCKED,
                {VerificationReason.OBSERVATION_TYPE_MISMATCH},
                accepted_ids,
            )
        if matched:
            return _result(
                contract,
                context,
                GoalVerificationStatus.FAILED,
                {VerificationReason.FAILURE_POSTCONDITION_MET},
                accepted_ids,
            )

    missing = {
        condition.criterion_id
        for condition in contract.success_postconditions
        if condition.criterion_id not in observations
    }
    if missing:
        return _result(
            contract,
            context,
            GoalVerificationStatus.CONTINUE,
            {VerificationReason.MISSING_REQUIRED_EVIDENCE},
            accepted_ids,
        )

    for condition in contract.success_postconditions:
        matched = _matches(condition, observations[condition.criterion_id])
        if matched is None:
            return _result(
                contract,
                context,
                GoalVerificationStatus.BLOCKED,
                {VerificationReason.OBSERVATION_TYPE_MISMATCH},
                accepted_ids,
            )
        if not matched:
            return _result(
                contract,
                context,
                GoalVerificationStatus.CONTINUE,
                {VerificationReason.SUCCESS_POSTCONDITION_NOT_MET},
                accepted_ids,
            )

    return _result(
        contract,
        context,
        GoalVerificationStatus.SUCCEEDED,
        {VerificationReason.VERIFIED},
        accepted_ids,
    )
