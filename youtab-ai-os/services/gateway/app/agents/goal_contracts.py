"""Pure contracts for bounded, independently verified agent goals.

These models deliberately contain no executable predicates or arbitrary payloads.
An authorized runtime may choose its own plan and tools, but it cannot turn its
own claim into success: only evidence from the independently named verifier can
satisfy the deterministic postconditions declared here.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

Identifier = Annotated[
    str,
    StringConstraints(
        min_length=3,
        max_length=128,
        pattern=r"^[a-z0-9][a-z0-9._:-]*$",
        strip_whitespace=True,
    ),
]
Sha256Digest = Annotated[
    str,
    StringConstraints(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$"),
]
BoundedObservationText = Annotated[str, StringConstraints(max_length=100_000)]


class GoalContractError(ValueError):
    """A goal cannot be represented without weakening its safety contract."""


class StrictGoalModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class BoundedExecutionPolicy(StrictGoalModel):
    """Every dimension that could otherwise make an agent loop unbounded."""

    max_iterations: int = Field(ge=1, le=10_000)
    max_elapsed_seconds: int = Field(ge=1, le=31_536_000)
    max_cost_microunits: int = Field(ge=0, le=10**18)
    max_input_tokens: int = Field(ge=1, le=10**12)
    max_output_tokens: int = Field(ge=1, le=10**12)
    max_retries: int = Field(ge=0, le=100)


class VerifierPolicy(StrictGoalModel):
    """Pins the independent authority and freshness policy for evidence."""

    verifier_id: Identifier
    verifier_version: Identifier
    policy_version: Identifier
    max_evidence_age_seconds: int = Field(ge=1, le=31_536_000)


class DelegationRequest(StrictGoalModel):
    """An attenuation request; the runtime, not the caller, mints the lease."""

    lease_id: Identifier
    capabilities: tuple[Identifier, ...] = Field(min_length=1, max_length=256)
    tools: tuple[Identifier, ...] = Field(default=(), max_length=256)
    ttl_seconds: int = Field(ge=1, le=31_536_000)

    @model_validator(mode="after")
    def _unique_authority(self) -> DelegationRequest:
        if len(self.capabilities) != len(set(self.capabilities)):
            raise GoalContractError("delegation_capabilities_must_be_unique")
        if len(self.tools) != len(set(self.tools)):
            raise GoalContractError("delegation_tools_must_be_unique")
        return self


class ExactPostcondition(StrictGoalModel):
    kind: Literal["exact"] = "exact"
    criterion_id: Identifier
    expected: BoundedObservationText | int

    @model_validator(mode="after")
    def _reject_boolean_as_integer(self) -> ExactPostcondition:
        if isinstance(self.expected, bool):
            raise GoalContractError("exact_boolean_requires_boolean_postcondition")
        return self


class BooleanPostcondition(StrictGoalModel):
    kind: Literal["boolean"] = "boolean"
    criterion_id: Identifier
    expected: bool


class NumericBoundedPostcondition(StrictGoalModel):
    kind: Literal["numeric_bounded"] = "numeric_bounded"
    criterion_id: Identifier
    minimum: int
    maximum: int

    @model_validator(mode="after")
    def _ordered_bounds(self) -> NumericBoundedPostcondition:
        if self.minimum > self.maximum:
            raise GoalContractError("numeric_postcondition_bounds_invalid")
        return self


Postcondition = Annotated[
    ExactPostcondition | BooleanPostcondition | NumericBoundedPostcondition,
    Field(discriminator="kind"),
]


class GoalContract(StrictGoalModel):
    """Immutable goal definition whose success is externally provable."""

    schema_version: Literal["1.0"] = "1.0"
    goal_kind: Literal["no_effect_response"] = "no_effect_response"
    tenant_id: Identifier
    user_id: Identifier
    goal_id: Identifier
    objective_sha256: Sha256Digest
    agent_id: Identifier
    delegation: DelegationRequest
    execution_policy: BoundedExecutionPolicy
    verifier_policy: VerifierPolicy
    success_postconditions: tuple[Postcondition, ...] = Field(min_length=1, max_length=256)
    failure_postconditions: tuple[Postcondition, ...] = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def _independent_and_unambiguous(self) -> GoalContract:
        if self.agent_id == self.verifier_policy.verifier_id:
            raise GoalContractError("agent_cannot_verify_its_own_goal")
        if self.delegation.ttl_seconds > self.execution_policy.max_elapsed_seconds:
            raise GoalContractError("delegation_cannot_outlive_execution_policy")
        criteria = [
            condition.criterion_id
            for condition in (*self.success_postconditions, *self.failure_postconditions)
        ]
        if len(criteria) != len(set(criteria)):
            raise GoalContractError("postcondition_criterion_ids_must_be_unique")
        return self
