"""Strict, payload-free authority contracts for durable external effects."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Identifier = Annotated[
    str,
    StringConstraints(
        min_length=3, max_length=128, pattern=r"^[a-z0-9][a-z0-9._:-]*$", strip_whitespace=True
    ),
]
Digest = Annotated[str, StringConstraints(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")]
Version = Annotated[
    str,
    StringConstraints(
        min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9._:-]*$", strip_whitespace=True
    ),
]
EffectRisk = Literal["low", "medium", "high", "critical"]
Reversibility = Literal["reversible", "compensatable", "irreversible"]
ReceiptKind = Literal[
    "dispatch_result", "indeterminate_classification", "reconciliation", "postcondition"
]
ReceiptOutcome = Literal[
    "applied", "not_applied", "unknown", "verified", "rejected", "inconclusive"
]
_INTENT_DOMAIN = b"youtab.effect.intent.v1\x00"
_RECEIPT_DOMAIN = b"youtab.effect.receipt.v1\x00"


class EffectContractError(ValueError):
    """The effect cannot be represented without weakening its safety contract."""


class _FrozenContract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class EffectPrecondition(_FrozenContract):
    condition_kind: Identifier
    observation_ref: Identifier
    expected_digest: Digest


class EffectPostcondition(_FrozenContract):
    condition_kind: Identifier
    observation_ref: Identifier
    expected_digest: Digest


class CompensationPlan(_FrozenContract):
    effect_kind: Identifier
    schema_id: Identifier
    schema_version: Version
    resource_ref: Identifier
    arguments_ref: Identifier
    arguments_digest: Digest
    preconditions: tuple[EffectPrecondition, ...] = Field(min_length=1, max_length=32)
    postconditions: tuple[EffectPostcondition, ...] = Field(min_length=1, max_length=32)


class ApprovalBinding(_FrozenContract):
    approval_request_id: Identifier
    decision_id: Identifier
    authorization_kind: Literal["human_review", "machine_policy"]
    effect_digest: Digest
    policy_epoch: Identifier
    delegation_authority_epoch: Identifier
    reviewer_authority_epoch: Identifier
    authorized_by_user_id: Identifier | None = None
    machine_authority_id: Identifier
    machine_authority_version: Version
    expires_at: datetime

    @model_validator(mode="after")
    def _aware_expiry(self) -> ApprovalBinding:
        if self.expires_at.tzinfo is None or self.expires_at.utcoffset() is None:
            raise EffectContractError("approval_expiry_must_be_timezone_aware")
        if self.authorization_kind == "human_review":
            if self.authorized_by_user_id is None:
                raise EffectContractError("human_authorization_requires_reviewer")
            if (self.machine_authority_id, self.machine_authority_version) != (
                "not-applicable",
                "not-applicable",
            ):
                raise EffectContractError("human_authorization_cannot_claim_machine_authority")
            if self.reviewer_authority_epoch == "not-applicable":
                raise EffectContractError("human_authorization_requires_reviewer_epoch")
        else:
            if self.authorized_by_user_id is not None:
                raise EffectContractError("machine_authorization_cannot_claim_reviewer")
            if self.reviewer_authority_epoch != "not-applicable":
                raise EffectContractError("machine_authorization_cannot_claim_reviewer_epoch")
            if "not-applicable" in (
                self.machine_authority_id,
                self.machine_authority_version,
            ):
                raise EffectContractError("machine_authorization_requires_versioned_authority")
        return self


class EffectIntentDraft(_FrozenContract):
    schema_version: Literal["1.0"] = "1.0"
    intent_id: Identifier
    tenant_id: Identifier
    principal_user_id: Identifier
    actor_kind: Literal["user", "agent", "service"]
    actor_id: Identifier
    agent_id: Identifier | None = None
    goal_run_id: Identifier | None = None
    delegation_lease_id: Identifier
    delegation_epoch: Identifier
    operation_key: Identifier
    operation_version: Version
    effect_kind: Identifier
    operation_schema_id: Identifier
    operation_schema_version: Version
    resource_ref: Identifier
    resource_version: Version
    arguments_ref: Identifier
    arguments_digest: Digest
    capability: Identifier
    delegation_authority_epoch: Identifier
    policy_epoch: Identifier
    adapter_id: Identifier
    adapter_version: Version
    credential_scope_ref: Identifier
    credential_version: Version
    risk: EffectRisk
    budget_microunits: int = Field(ge=0, le=10**18)
    preconditions: tuple[EffectPrecondition, ...] = Field(min_length=1, max_length=32)
    postconditions: tuple[EffectPostcondition, ...] = Field(min_length=1, max_length=32)
    reversibility: Reversibility
    compensation: CompensationPlan | None = None
    irreversible_reason: str | None = Field(default=None, min_length=12, max_length=512)
    idempotency_key: Identifier
    max_attempts: int = Field(default=1, ge=1, le=101)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _fail_closed_shape(self) -> EffectIntentDraft:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise EffectContractError("intent_created_at_must_be_timezone_aware")
        if "legacy-unversioned" in (
            self.policy_epoch,
            self.delegation_authority_epoch,
        ):
            raise EffectContractError("legacy_epoch_cannot_authorize_effect")
        if self.actor_kind == "user" and self.actor_id != self.principal_user_id:
            raise EffectContractError("user_actor_must_match_authenticated_principal")
        if self.actor_kind == "agent" and self.agent_id != self.actor_id:
            raise EffectContractError("agent_actor_must_match_bound_agent")
        if self.actor_kind != "agent" and self.agent_id is not None:
            raise EffectContractError("agent_id_is_valid_only_for_agent_actor")
        if self.reversibility == "compensatable" and self.compensation is None:
            raise EffectContractError("compensatable_effect_requires_plan")
        if self.reversibility != "compensatable" and self.compensation is not None:
            raise EffectContractError("compensation_is_valid_only_for_compensatable_effect")
        if self.reversibility == "irreversible" and self.irreversible_reason is None:
            raise EffectContractError("irreversible_effect_requires_rationale")
        if self.reversibility != "irreversible" and self.irreversible_reason is not None:
            raise EffectContractError("irreversible_reason_is_valid_only_for_irreversible_effect")
        return self


class EffectIntent(EffectIntentDraft):
    authorization: ApprovalBinding | None = None

    @model_validator(mode="after")
    def _bound_approval(self) -> EffectIntent:
        if self.authorization is None:
            raise EffectContractError("effect_requires_canonical_authorization")
        if self.authorization:
            if self.authorization.policy_epoch != self.policy_epoch:
                raise EffectContractError("approval_policy_epoch_mismatch")
            if self.authorization.delegation_authority_epoch != self.delegation_authority_epoch:
                raise EffectContractError("approval_delegation_authority_epoch_mismatch")
            if self.authorization.authorized_by_user_id == self.principal_user_id:
                raise EffectContractError("authenticated_principal_cannot_self_approve")
            if self.authorization.effect_digest != effect_intent_digest(self):
                raise EffectContractError("approval_effect_digest_mismatch")
            if self.authorization.expires_at <= self.created_at:
                raise EffectContractError("approval_expired_before_intent_creation")
            if (
                self.risk in ("high", "critical") or self.reversibility == "irreversible"
            ) and self.authorization.authorization_kind != "human_review":
                raise EffectContractError("high_consequence_effect_requires_human_review")
        return self


class EffectReceipt(_FrozenContract):
    schema_version: Literal["1.0"] = "1.0"
    receipt_id: Identifier
    intent_id: Identifier
    tenant_id: Identifier
    principal_user_id: Identifier
    intent_digest: Digest
    attempt_number: int = Field(ge=1, le=101)
    receipt_number: int = Field(ge=1, le=1000)
    receipt_kind: ReceiptKind
    outcome: ReceiptOutcome
    adapter_id: Identifier
    adapter_version: Version
    provider_effect_ref_digest: Digest | None = None
    provider_receipt_digest: Digest | None = None
    observation_digest: Digest
    verifier_id: Identifier | None = None
    verifier_version: Version | None = None
    verifier_policy_version: Identifier | None = None
    observed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _verified_shape(self) -> EffectReceipt:
        if self.observed_at.tzinfo is None or self.observed_at.utcoffset() is None:
            raise EffectContractError("receipt_observed_at_must_be_timezone_aware")
        fields = (self.verifier_id, self.verifier_version, self.verifier_policy_version)
        complete = all(value is not None for value in fields)
        if any(value is not None for value in fields) != complete:
            raise EffectContractError("verifier_identity_must_be_complete")
        if self.receipt_kind == "postcondition":
            if self.outcome not in ("verified", "rejected", "inconclusive"):
                raise EffectContractError("postcondition_receipt_outcome_invalid")
            if not complete:
                raise EffectContractError("postcondition_receipt_requires_independent_verifier")
            if self.verifier_id in (self.adapter_id, self.principal_user_id):
                raise EffectContractError("effect_actor_or_adapter_cannot_verify_postcondition")
        elif self.receipt_kind == "indeterminate_classification":
            if self.outcome != "unknown":
                raise EffectContractError("classification_receipt_must_be_unknown")
            if complete:
                raise EffectContractError("classification_receipt_cannot_claim_verification")
        elif self.outcome not in ("applied", "not_applied", "unknown"):
            raise EffectContractError("dispatch_receipt_outcome_invalid")
        elif complete:
            raise EffectContractError("dispatch_receipt_cannot_claim_postcondition_verification")
        return self


def _canonical_bytes(payload: dict[str, object]) -> bytes:
    try:
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    except (TypeError, ValueError) as exc:
        raise EffectContractError("effect_contract_is_not_canonical_json") from exc


def effect_intent_digest(intent: EffectIntentDraft) -> str:
    payload = intent.model_dump(mode="json", exclude={"intent_id", "created_at", "authorization"})
    return hashlib.sha256(_INTENT_DOMAIN + _canonical_bytes(payload)).hexdigest()


def effect_receipt_digest(receipt: EffectReceipt) -> str:
    payload = receipt.model_dump(mode="json", exclude={"receipt_id"})
    return hashlib.sha256(_RECEIPT_DOMAIN + _canonical_bytes(payload)).hexdigest()
