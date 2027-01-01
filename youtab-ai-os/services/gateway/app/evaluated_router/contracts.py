"""Bounded, payload-free contracts for the WP-09 evaluated Router.

This seam accepts governance and measurement facts, never prompts, responses,
credentials or endpoints.  The future WP-08 integration may translate its
authenticated execution context into :class:`EvaluatedRouteRequest` and must
still execute the selected Engine through its own authority-preserving path.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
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
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Modality = Literal["text", "image", "audio", "video", "embedding"]


def _default_modalities() -> frozenset[Modality]:
    return frozenset({"text"})


class RouterRefusalError(ValueError):
    """No Engine can be selected without weakening declared constraints."""


class StrictRouterModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


class RequiredCapabilities(StrictRouterModel):
    min_context_window: int = Field(default=1, ge=1, le=10_000_000)
    modalities: frozenset[Modality] = Field(default_factory=_default_modalities, max_length=5)
    structured_output: bool = False
    tool_calling: bool = False
    function_calling: bool = False
    native_state: bool = False
    prompt_cache: bool = False
    semantic_streaming: bool = False
    cancellation: bool = False
    retry: bool = False
    usage_accounting: bool = False
    native_extensions: frozenset[Identifier] = Field(default_factory=frozenset, max_length=32)


class EvaluationEvidence(StrictRouterModel):
    suite_id: Identifier
    evidence_sha256: Digest
    evaluated_at: datetime
    valid_until: datetime
    quality_score: float = Field(ge=0.0, le=1.0)
    p95_latency_ms: int = Field(ge=0, le=3_600_000)
    cost_microunits: int = Field(ge=0, le=10**15)
    availability_ppm: int = Field(ge=0, le=1_000_000)

    @field_validator("evaluated_at", "valid_until")
    @classmethod
    def _timestamps_are_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise RouterRefusalError("evaluation_timestamp_must_be_timezone_aware")
        return value

    @model_validator(mode="after")
    def _valid_window(self) -> EvaluationEvidence:
        if self.valid_until <= self.evaluated_at:
            raise RouterRefusalError("evaluation_validity_window_invalid")
        return self


class RollbackTarget(StrictRouterModel):
    """Reference whose facts must resolve to another candidate at selection time."""

    engine_id: Identifier
    policy_id: Identifier
    policy_epoch: int = Field(ge=1)
    policy_evidence_sha256: Digest
    evaluation_evidence_sha256: Digest


class EngineCandidate(StrictRouterModel):
    """Trusted projection from Registry + activation/evaluation control planes."""

    engine_id: Identifier
    provider_id: Identifier
    policy_admitted: bool
    admission_policy_id: Identifier
    admission_policy_epoch: int = Field(ge=1)
    enabled: bool
    tenant_ids: frozenset[Identifier] = Field(min_length=1, max_length=10_000)
    deployment_mode: Literal["local", "cloud", "hybrid"]
    regions: frozenset[Identifier] = Field(min_length=1, max_length=64)
    data_egress: bool
    context_window: int = Field(ge=1, le=10_000_000)
    modalities: frozenset[Literal["text", "image", "audio", "video", "embedding"]] = Field(
        min_length=1, max_length=5
    )
    structured_output: bool
    tool_calling: bool
    function_calling: bool
    native_state: bool
    prompt_cache: bool
    semantic_streaming: bool
    cancellation: bool
    retry: bool
    usage_accounting: bool
    native_extensions: frozenset[Identifier] = Field(default_factory=frozenset, max_length=32)
    evaluation: EvaluationEvidence
    policy_evidence_sha256: Digest
    rollback_target: RollbackTarget | None = None


class RoutePolicy(StrictRouterModel):
    policy_id: Identifier
    policy_epoch: int = Field(ge=1)
    admitted_engine_ids: frozenset[Identifier] = Field(min_length=1, max_length=2_048)
    permitted_deployment_modes: frozenset[Literal["local", "cloud", "hybrid"]] = Field(
        min_length=1, max_length=3
    )
    permitted_regions: frozenset[Identifier] = Field(min_length=1, max_length=64)
    allow_data_egress: bool
    min_quality_score: float = Field(ge=0.0, le=1.0)
    max_p95_latency_ms: int = Field(ge=1, le=3_600_000)
    max_cost_microunits: int = Field(ge=0, le=10**15)
    min_availability_ppm: int = Field(ge=0, le=1_000_000)
    max_candidates: int = Field(default=256, ge=1, le=2_048)


class EvaluatedRouteRequest(StrictRouterModel):
    request_id: Identifier
    tenant_id: Identifier
    execution_region: Identifier
    policy: RoutePolicy
    required: RequiredCapabilities
    evaluated_at: datetime
    previous_engine_id: Identifier | None = None

    @field_validator("evaluated_at")
    @classmethod
    def _decision_time_is_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise RouterRefusalError("decision_timestamp_must_be_timezone_aware")
        return value


class EvaluatedRouteResult(StrictRouterModel):
    schema_version: Literal["1.0"] = "1.0"
    request_id: Identifier
    tenant_id: Identifier
    policy_id: Identifier
    policy_epoch: int
    selected_engine_id: Identifier
    rollback_engine_id: Identifier
    rollback_policy_id: Identifier
    rollback_policy_epoch: int = Field(ge=1)
    fallback_used: bool
    fallback_from_engine_id: Identifier | None
    decision_reason: Literal["best_current_evidence", "explicit_known_engine_reselection"]
    considered_engine_count: int = Field(ge=1, le=2_048)
    policy_evidence_sha256: Digest
    evaluation_evidence_sha256: Digest
    rollback_policy_evidence_sha256: Digest
    rollback_evaluation_evidence_sha256: Digest
