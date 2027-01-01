"""Immutable contracts for canonical evidence-governed Learning adoption."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SHA256_PATTERN = r"^[0-9a-f]{64}$"
ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:/-]{1,127}$"
AGENT_IDENTIFIER_PATTERN = r"^[a-z0-9][a-z0-9._:-]{2,127}$"

# These are per-request/per-continuation admission bounds, not a durable corpus
# ceiling.  Large corpora remain reachable through successive durable
# continuations while every individual parse and execution stage stays bounded.
MAX_PUBLIC_LEARNING_REQUEST_BYTES = 1_048_576
MAX_LEARNING_SOURCE_REFS = 4_096
MAX_LEARNING_STAGE_SOURCE_LIMIT = 256
MAX_LEARNING_EVIDENCE_REFS = 512
MAX_LEARNING_OBJECT_FIELDS = 128
MAX_LEARNING_OBJECT_BYTES = 65_536
# Opaque source URIs may carry durable semantic provenance and legitimately
# exceed compact identifiers. Keep them bounded without truncating that horizon.
MAX_LEARNING_SOURCE_REF_LENGTH = 4_096


def canonical_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def semantic_digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _require_bounded_object(value: dict[str, Any], *, field_name: str) -> None:
    if len(value) > MAX_LEARNING_OBJECT_FIELDS:
        raise ValueError(f"{field_name}_has_too_many_fields")
    try:
        encoded = canonical_json(value).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name}_must_be_finite_json") from exc
    if len(encoded) > MAX_LEARNING_OBJECT_BYTES:
        raise ValueError(f"{field_name}_too_large")


class FrozenContract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TrainingExportManifest(FrozenContract):
    """Rights-bound export manifest; sources remain resolvable opaque references."""

    export_id: str = Field(pattern=ID_PATTERN, max_length=96)
    rights_basis: str = Field(pattern=ID_PATTERN, max_length=64)
    consent_ref: str = Field(pattern=r"^consent://[^\s]+$", max_length=256)
    purpose: str = Field(pattern=ID_PATTERN, max_length=96)
    content_digest: str = Field(pattern=SHA256_PATTERN)
    source_refs: tuple[str, ...] = Field(min_length=1, max_length=MAX_LEARNING_SOURCE_REFS)

    @model_validator(mode="after")
    def sources_are_governed_and_resolvable(self) -> Self:
        if any(
            not ref.startswith(("memory://verified/", "evidence://", "artifact://"))
            for ref in self.source_refs
        ):
            raise ValueError("training_export_source_not_governed")
        if any(len(ref) > MAX_LEARNING_SOURCE_REF_LENGTH for ref in self.source_refs):
            raise ValueError("training_export_source_ref_too_long")
        if len(set(self.source_refs)) != len(self.source_refs):
            raise ValueError("training_export_sources_must_be_unique")
        return self


class ExecutionReceipt(FrozenContract):
    evidence_id: str = Field(pattern=ID_PATTERN, max_length=96)
    execution_id: str = Field(pattern=ID_PATTERN, max_length=96)
    adoption_event_id: str = Field(pattern=ID_PATTERN, max_length=96)
    candidate_id: str = Field(pattern=ID_PATTERN, max_length=96)
    artifact_digest: str = Field(pattern=SHA256_PATTERN)
    provider_receipt_ref: str = Field(pattern=r"^provider://[^\s]+$", max_length=256)
    outcome: str = Field(pattern=r"^(success|failed|partial|unknown)$")
    issuer_id: str = Field(pattern=ID_PATTERN, max_length=96)
    observed_at: datetime
    authentication_tag: str = Field(pattern=SHA256_PATTERN)


class LearningContinuation(FrozenContract):
    cursor: str = Field(min_length=1, max_length=512)
    # This is a durable snapshot, not one public request.  Its ordered horizon
    # may grow beyond any single admission batch; execution remains bounded by
    # ``stage_source_limit``.
    remaining_source_refs: tuple[str, ...]
    accumulated_evidence_refs: tuple[str, ...]

    @model_validator(mode="after")
    def bounded_refs(self) -> Self:
        refs = self.remaining_source_refs + self.accumulated_evidence_refs
        if any(len(ref) > MAX_LEARNING_SOURCE_REF_LENGTH for ref in refs):
            raise ValueError("learning_continuation_ref_too_long")
        return self

    def advance(
        self, *, processed_source_refs: tuple[str, ...], evidence_refs: tuple[str, ...]
    ) -> Self:
        """Advance one bounded stage without dropping the unprocessed horizon."""

        if not processed_source_refs:
            raise ValueError("learning_continuation_stage_must_make_progress")
        if len(processed_source_refs) > MAX_LEARNING_STAGE_SOURCE_LIMIT:
            raise ValueError("learning_continuation_stage_too_large")
        if len(evidence_refs) > MAX_LEARNING_STAGE_SOURCE_LIMIT:
            raise ValueError("learning_continuation_evidence_stage_too_large")
        prefix = self.remaining_source_refs[: len(processed_source_refs)]
        if prefix != processed_source_refs:
            raise ValueError("learning_continuation_must_process_the_next_exact_stage")
        if len(set(evidence_refs)) != len(evidence_refs):
            raise ValueError("learning_continuation_evidence_must_be_unique")
        accumulated = self.accumulated_evidence_refs + evidence_refs
        if len(set(accumulated)) != len(accumulated):
            raise ValueError("learning_continuation_cannot_duplicate_evidence")
        remaining = self.remaining_source_refs[len(processed_source_refs) :]
        return type(self).model_validate(
            {
                "cursor": processed_source_refs[-1],
                "remaining_source_refs": remaining,
                "accumulated_evidence_refs": accumulated,
            }
        )


class LearningContinuationRequest(FrozenContract):
    """Authority-bound request whose complete horizon is persisted before work."""

    continuation_id: str = Field(pattern=AGENT_IDENTIFIER_PATTERN, max_length=96)
    tenant_id: str = Field(pattern=AGENT_IDENTIFIER_PATTERN, max_length=64)
    user_id: str = Field(pattern=AGENT_IDENTIFIER_PATTERN, max_length=64)
    idempotency_key: str = Field(pattern=ID_PATTERN, min_length=8, max_length=128)
    authority_epoch: int = Field(ge=1)
    # Cardinality is intentionally not a corpus ceiling.  The public 1 MiB
    # admission limit and per-reference bound cap each request, while the
    # persisted ordered list and digest preserve the complete durable horizon.
    source_refs: tuple[str, ...] = Field(min_length=1)
    stage_source_limit: int = Field(ge=1, le=MAX_LEARNING_STAGE_SOURCE_LIMIT)

    @model_validator(mode="after")
    def governed_unique_sources(self) -> Self:
        if any(
            not ref.startswith(("memory://verified/", "evidence://", "artifact://"))
            for ref in self.source_refs
        ):
            raise ValueError("learning_continuation_source_not_governed")
        if any(len(ref) > MAX_LEARNING_SOURCE_REF_LENGTH for ref in self.source_refs):
            raise ValueError("learning_continuation_source_ref_too_long")
        if len(self.source_refs) != len(set(self.source_refs)):
            raise ValueError("learning_continuation_sources_must_be_unique")
        if len(canonical_json(self.model_dump(mode="json")).encode("utf-8")) > (
            MAX_PUBLIC_LEARNING_REQUEST_BYTES
        ):
            raise ValueError("learning_continuation_request_too_large")
        return self


class NativeIntelligenceBoundary(FrozenContract):
    work_package: str = Field(pattern=r"^WP-NI-01$")
    output_kind: str = Field(pattern=r"^candidate_input$")
    may_activate: bool = False
    may_self_certify: bool = False

    @model_validator(mode="after")
    def cannot_gain_authority(self) -> Self:
        if self.may_activate or self.may_self_certify:
            raise ValueError("native_intelligence_has_no_activation_authority")
        return self


class CandidateState(StrEnum):
    QUARANTINED = "quarantined"
    EVALUATING = "evaluating"
    REJECTED = "rejected"
    UNCERTAIN = "uncertain"
    ELIGIBLE = "eligible"
    ADOPTED = "adopted"
    SUPERSEDED = "superseded"
    ROLLED_BACK = "rolled_back"
    REVOKED = "revoked"


class EvaluationVerdict(StrEnum):
    PASS = "PASS"  # noqa: S105
    FAIL = "FAIL"
    UNCERTAIN = "UNCERTAIN"

    @property
    def db_value(self) -> str:
        return self.value.lower()


class RightsLifecycleKind(StrEnum):
    WITHDRAW = "withdraw"
    EXPIRE = "expire"
    SUPERSEDE = "supersede"


class CandidateRegistration(FrozenContract):
    candidate_id: str = Field(pattern=ID_PATTERN, max_length=96)
    tenant_id: str = Field(pattern=ID_PATTERN, max_length=64)
    product_id: str = Field(pattern=ID_PATTERN, max_length=64)
    owner_type: str = Field(pattern=r"^(user|project|agent|system)$")
    owner_user_id: str | None = Field(default=None, max_length=64)
    owner_project_id: str | None = Field(default=None, max_length=64)
    owner_agent_id: str | None = Field(default=None, max_length=128)
    learning_plane: str = Field(pattern=r"^(knowledge|skill|profile|adapter|model_weight|dataset)$")
    candidate_kind: str = Field(pattern=ID_PATTERN, max_length=32)
    artifact_ref: str = Field(min_length=3, max_length=256)
    artifact_digest: str = Field(pattern=SHA256_PATTERN)
    provenance_digest: str = Field(pattern=SHA256_PATTERN)
    producer_principal_id: str = Field(pattern=ID_PATTERN, max_length=96)
    metadata: dict[str, Any]

    @model_validator(mode="after")
    def owner_is_well_formed(self) -> Self:
        owners = {
            "user": self.owner_user_id,
            "project": self.owner_project_id,
            "agent": self.owner_agent_id,
        }
        if self.owner_type == "system" and any(owners.values()):
            raise ValueError("system_candidate_cannot_name_owner")
        if self.owner_type != "system" and owners[self.owner_type] is None:
            raise ValueError("candidate_owner_identity_required")
        if self.owner_type != "system" and any(
            value is not None for kind, value in owners.items() if kind != self.owner_type
        ):
            raise ValueError("candidate_may_name_only_its_declared_owner")
        _require_bounded_object(self.metadata, field_name="candidate_metadata")
        return self


class EvidenceReference(FrozenContract):
    evidence_id: str = Field(pattern=ID_PATTERN, max_length=96)
    evidence_digest: str = Field(pattern=SHA256_PATTERN)
    source_ref: str = Field(min_length=3, max_length=256)
    source_digest: str = Field(pattern=SHA256_PATTERN)
    issuer_id: str = Field(pattern=ID_PATTERN, max_length=96)
    observed_at: datetime
    valid_until: datetime | None = None


class EvidenceRegistration(EvidenceReference):
    tenant_id: str = Field(pattern=ID_PATTERN, max_length=64)
    candidate_id: str = Field(pattern=ID_PATTERN, max_length=96)
    evidence_type: str = Field(pattern=ID_PATTERN, max_length=32)
    epistemic_class: str = Field(
        pattern=r"^(observation|user_assertion|model_inference|hypothesis|tool_result|external_evidence|verified_fact|disputed|unknown)$"
    )
    issuer_type: str = Field(pattern=ID_PATTERN, max_length=24)
    rights_basis: str | None = Field(default=None, max_length=32)
    consent_ref: str | None = Field(default=None, max_length=256)
    detail: dict[str, Any]

    @model_validator(mode="after")
    def detail_is_bounded(self) -> Self:
        _require_bounded_object(self.detail, field_name="evidence_detail")
        return self


class EvaluationDecision(FrozenContract):
    evaluation_id: str = Field(pattern=ID_PATTERN, max_length=96)
    tenant_id: str = Field(pattern=ID_PATTERN, max_length=64)
    candidate_id: str = Field(pattern=ID_PATTERN, max_length=96)
    verdict: EvaluationVerdict
    evaluator_type: str = Field(pattern=ID_PATTERN, max_length=24)
    evaluator_id: str = Field(pattern=ID_PATTERN, max_length=96)
    producer_principal_id: str = Field(pattern=ID_PATTERN, max_length=96)
    engine_identity: str | None = Field(default=None, max_length=256)
    evidence: tuple[EvidenceReference, ...] = Field(
        min_length=1, max_length=MAX_LEARNING_EVIDENCE_REFS
    )
    evaluated_at: datetime

    @model_validator(mode="after")
    def independent_ordered_evidence(self) -> Self:
        ids = tuple(x.evidence_id for x in self.evidence)
        if ids != tuple(sorted(set(ids))):
            raise ValueError("evidence_must_be_unique_and_sorted")
        if (
            self.verdict is EvaluationVerdict.PASS
            and self.evaluator_id == self.producer_principal_id
        ):
            raise ValueError("independent_verifier_required_for_pass")
        return self


class EligibilityRequest(FrozenContract):
    eligibility_id: str = Field(pattern=ID_PATTERN, max_length=96)
    tenant_id: str = Field(pattern=ID_PATTERN, max_length=64)
    candidate_id: str = Field(pattern=ID_PATTERN, max_length=96)
    evaluation_id: str = Field(pattern=ID_PATTERN, max_length=96)
    rights_bundle_digest: str = Field(pattern=SHA256_PATTERN)
    provenance_bundle_digest: str = Field(pattern=SHA256_PATTERN)
    rollback_plan_digest: str = Field(pattern=SHA256_PATTERN)
    deployment_safety_digest: str = Field(pattern=SHA256_PATTERN)
    authority_snapshot_digest: str = Field(pattern=SHA256_PATTERN)
    issued_by: str = Field(pattern=ID_PATTERN, max_length=96)
    valid_from: datetime
    valid_until: datetime | None = None


class RightsLifecycleRequest(FrozenContract):
    """Authenticated, immediate transition of one contribution's rights."""

    event_id: str = Field(pattern=ID_PATTERN, max_length=96)
    tenant_id: str = Field(pattern=ID_PATTERN, max_length=64)
    contribution_id: str = Field(pattern=ID_PATTERN, max_length=96)
    event_kind: RightsLifecycleKind
    authority_ref: str = Field(min_length=3, max_length=256)
    actor_user_id: str | None = Field(default=None, max_length=64)
    actor_agent_id: str | None = Field(default=None, max_length=64)
    reason: str = Field(min_length=3, max_length=2048)

    @model_validator(mode="after")
    def actor_is_unambiguous(self) -> Self:
        if (self.actor_user_id is None) == (self.actor_agent_id is None):
            raise ValueError("exactly_one_rights_lifecycle_actor_required")
        return self


class BindingKey(FrozenContract):
    tenant_id: str = Field(pattern=ID_PATTERN, max_length=64)
    product_id: str = Field(pattern=ID_PATTERN, max_length=64)
    learning_plane: str = Field(pattern=ID_PATTERN, max_length=24)
    binding_key: str = Field(pattern=ID_PATTERN, max_length=128)


class AdoptionRequest(FrozenContract):
    event_id: str = Field(pattern=ID_PATTERN, max_length=96)
    binding: BindingKey
    candidate_id: str = Field(pattern=ID_PATTERN, max_length=96)
    eligibility_id: str = Field(pattern=ID_PATTERN, max_length=96)
    expected_generation: int = Field(ge=0)
    authority_snapshot_digest: str = Field(pattern=SHA256_PATTERN)
    actor_user_id: str | None = Field(default=None, max_length=64)
    actor_agent_id: str | None = Field(default=None, max_length=128)
    reason: str = Field(min_length=3, max_length=2048)
    idempotency_key: str = Field(pattern=ID_PATTERN, max_length=128)

    @model_validator(mode="after")
    def actor_is_unambiguous(self) -> Self:
        if (self.actor_user_id is None) == (self.actor_agent_id is None):
            raise ValueError("exactly_one_adoption_actor_required")
        return self


class RollbackRequest(FrozenContract):
    event_id: str = Field(pattern=ID_PATTERN, max_length=96)
    binding: BindingKey
    expected_generation: int = Field(ge=1)
    exact_target_event_id: str = Field(pattern=ID_PATTERN, max_length=96)
    authority_snapshot_digest: str = Field(pattern=SHA256_PATTERN)
    actor_user_id: str | None = Field(default=None, max_length=64)
    actor_agent_id: str | None = Field(default=None, max_length=128)
    reason: str = Field(min_length=3, max_length=2048)
    idempotency_key: str = Field(pattern=ID_PATTERN, max_length=128)

    @model_validator(mode="after")
    def actor_is_unambiguous(self) -> Self:
        if (self.actor_user_id is None) == (self.actor_agent_id is None):
            raise ValueError("exactly_one_rollback_actor_required")
        return self


class RevokeRequest(FrozenContract):
    event_id: str = Field(pattern=ID_PATTERN, max_length=96)
    binding: BindingKey
    expected_generation: int = Field(ge=1)
    authority_snapshot_digest: str = Field(pattern=SHA256_PATTERN)
    actor_user_id: str | None = Field(default=None, max_length=64)
    actor_agent_id: str | None = Field(default=None, max_length=128)
    reason: str = Field(min_length=3, max_length=2048)
    idempotency_key: str = Field(pattern=ID_PATTERN, max_length=128)

    @model_validator(mode="after")
    def actor_is_unambiguous(self) -> Self:
        if (self.actor_user_id is None) == (self.actor_agent_id is None):
            raise ValueError("exactly_one_revocation_actor_required")
        return self
