"""HTTP-only contracts for governed Learning adoption mutations."""

from __future__ import annotations

from datetime import datetime

from app.learning_authority.contracts import (
    ID_PATTERN,
    SHA256_PATTERN,
    BindingKey,
    CandidateRegistration,
    EligibilityRequest,
    EvaluationDecision,
    EvidenceRegistration,
    RightsLifecycleKind,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_LEARNING_CONTRIBUTIONS_PER_BATCH = 256


class _StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AdoptBody(_StrictBody):
    event_id: str = Field(pattern=ID_PATTERN, max_length=96)
    binding: BindingKey
    candidate_id: str = Field(pattern=ID_PATTERN, max_length=96)
    eligibility_id: str = Field(pattern=ID_PATTERN, max_length=96)
    expected_generation: int = Field(ge=0)
    idempotency_key: str = Field(pattern=ID_PATTERN, max_length=128)
    reason: str = Field(min_length=3, max_length=2048)


class RollbackBody(_StrictBody):
    event_id: str = Field(pattern=ID_PATTERN, max_length=96)
    binding: BindingKey
    expected_generation: int = Field(ge=1)
    exact_target_event_id: str = Field(pattern=ID_PATTERN, max_length=96)
    idempotency_key: str = Field(pattern=ID_PATTERN, max_length=128)
    reason: str = Field(min_length=3, max_length=2048)


class RevokeBody(_StrictBody):
    event_id: str = Field(pattern=ID_PATTERN, max_length=96)
    binding: BindingKey
    expected_generation: int = Field(ge=1)
    idempotency_key: str = Field(pattern=ID_PATTERN, max_length=128)
    reason: str = Field(min_length=3, max_length=2048)


class ContributionBody(_StrictBody):
    contribution_id: str = Field(pattern=ID_PATTERN, max_length=96)
    source_kind: str = Field(pattern=ID_PATTERN, max_length=32)
    source_ref: str = Field(min_length=3, max_length=256)
    source_digest: str = Field(pattern=SHA256_PATTERN)
    epistemic_class: str = Field(max_length=32)
    rights_basis: str = Field(min_length=2, max_length=32)
    consent_ref: str | None = Field(default=None, max_length=256)
    authority_ref: str = Field(min_length=3, max_length=256)
    effective_at: datetime


class CandidateIntakeBody(_StrictBody):
    candidate: CandidateRegistration
    contributions: tuple[ContributionBody, ...] = Field(min_length=1)
    contribution_batch_offset: int = Field(
        default=0,
        ge=0,
        description=(
            "Zero-based offset in the candidate's immutable contribution sequence; "
            "retries must reproduce the exact ordered slice at this offset"
        ),
    )

    @model_validator(mode="after")
    def contribution_batch_is_bounded(self) -> CandidateIntakeBody:
        if len(self.contributions) > MAX_LEARNING_CONTRIBUTIONS_PER_BATCH:
            raise ValueError(
                "candidate_contribution_batch_too_large_retry_with_same_candidate_and_offset"
            )
        return self


class EvidenceBody(_StrictBody):
    evidence: EvidenceRegistration


class EvaluationBody(_StrictBody):
    evaluation: EvaluationDecision


class EligibilityBody(_StrictBody):
    eligibility: EligibilityRequest


class RightsLifecycleBody(_StrictBody):
    event_id: str = Field(pattern=ID_PATTERN, max_length=96)
    tenant_id: str = Field(pattern=ID_PATTERN, max_length=64)
    contribution_id: str = Field(pattern=ID_PATTERN, max_length=96)
    event_kind: RightsLifecycleKind
    authority_ref: str = Field(min_length=3, max_length=256)
    reason: str = Field(min_length=3, max_length=2048)


class IntakeResponse(BaseModel):
    object_id: str
    authority_state: str
    training_started: bool = False


class AuthorityEventResponse(BaseModel):
    event_id: str
    event_kind: str
    sequence: int
    event_hash: str = Field(pattern=SHA256_PATTERN)
    authority_state: str = "recorded"
    execution_status: str = "not_executed"
    training_started: bool = False


class BindingResponse(BaseModel):
    event_id: str
    event_kind: str
    sequence: int
    candidate_id: str
    event_hash: str = Field(pattern=SHA256_PATTERN)
    authority_state: str = "active"
    execution_status: str = "not_observed"


class RightsLifecycleResponse(BaseModel):
    event_id: str
    event_kind: RightsLifecycleKind
    contribution_id: str
    event_digest: str = Field(pattern=SHA256_PATTERN)
    effective_at: datetime
    authority_state: str = "rights_not_current"
