"""Strict, inert contracts for the versioned Engine Registry.

The Registry is inventory and evidence, not a router, executor, cognitive
authority, credential store, or activation mechanism.  All models are frozen,
bounded, and reject unknown fields.  No contract in this module performs I/O.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

OWNER_IDENTITY = "Eiman Ghazaei"
REGISTRY_SOURCE = "versioned_engine_registry"

Identifier = Annotated[
    str,
    StringConstraints(
        min_length=3,
        max_length=128,
        pattern=r"^[a-z0-9][a-z0-9._:-]*$",
        strip_whitespace=True,
    ),
]
EvidenceReference = Annotated[
    str,
    StringConstraints(
        min_length=3,
        max_length=256,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$",
        strip_whitespace=True,
    ),
]
JsonScalar = str | int | float | bool | None

_SECRET_VALUE_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,255}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,255}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}\b"),
)


class RegistryContractError(ValueError):
    """A deterministic Registry contract or lifecycle failure."""


class StrictRegistryModel(BaseModel):
    """Common immutable, fail-closed model configuration."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        use_enum_values=False,
    )


class AuthorizationStatus(str, Enum):
    UNAUTHORIZED = "unauthorized"
    AUTHORIZED = "authorized"
    LEGACY_UNVERIFIED = "legacy_unverified"


class DeploymentMode(str, Enum):
    LOCAL = "local"
    CLOUD = "cloud"
    HYBRID = "hybrid"


class EvaluationStatus(str, Enum):
    UNVERIFIED = "unverified"
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"
    STALE = "stale"


class RouteKind(str, Enum):
    DIRECT_ENGINE = "direct_engine"
    AGENT_DELEGATED = "agent_delegated"


class CredentialInstallationState(str, Enum):
    UNKNOWN = "unknown"
    ABSENT = "absent"
    INSTALLED = "installed"


class RuntimeActivationState(str, Enum):
    UNKNOWN = "unknown"
    INACTIVE = "inactive"
    ACTIVE = "active"


class ProductionAdmissionState(str, Enum):
    UNKNOWN = "unknown"
    NOT_ADMITTED = "not_admitted"
    ADMITTED = "admitted"


class ProviderAuthorization(StrictRegistryModel):
    """Owner authorization evidence, independent from every later state."""

    status: AuthorizationStatus
    owner_identity: str | None = Field(default=None, max_length=128)
    authorization_ref: EvidenceReference | None = None
    authorized_at: datetime | None = None

    @model_validator(mode="after")
    def _authorized_requires_owner_evidence(self) -> ProviderAuthorization:
        if self.status is AuthorizationStatus.AUTHORIZED:
            if self.owner_identity != OWNER_IDENTITY:
                raise RegistryContractError("authorized Provider requires exact Owner identity")
            if self.authorization_ref is None or self.authorized_at is None:
                raise RegistryContractError("authorized Provider requires audit evidence and time")
        elif any(
            value is not None
            for value in (
                self.owner_identity,
                self.authorization_ref,
                self.authorized_at,
            )
        ):
            raise RegistryContractError(
                "non-authorized Provider must not carry authorization evidence"
            )
        return self


class ProvenanceRecord(StrictRegistryModel):
    """Versioned origin of one migrated or newly admitted fact."""

    source: Literal["legacy_code_migration", "owner_control_plane"]
    source_ref: EvidenceReference
    recorded_at: datetime


class DisclosureRecord(StrictRegistryModel):
    """Material Provider processing and data-egress disclosure facts."""

    complete: bool
    provider_processing: str = Field(min_length=1, max_length=256)
    data_egress: bool
    endpoint_and_subprocessor: str = Field(min_length=1, max_length=256)
    residency: str = Field(min_length=1, max_length=128)
    retention: str = Field(min_length=1, max_length=128)
    training_on_inputs: str = Field(min_length=1, max_length=128)
    evidence_refs: tuple[EvidenceReference, ...] = Field(default=(), max_length=16)

    @model_validator(mode="after")
    def _complete_requires_evidence(self) -> DisclosureRecord:
        if self.complete and not self.evidence_refs:
            raise RegistryContractError("complete disclosure requires evidence")
        return self


class LegacyProviderProjection(StrictRegistryModel):
    """Compatibility-only projection for the pre-WP-06 Provider surface."""

    orchestrator_order: int | None = Field(default=None, ge=0, le=10_000)
    provider_type: str | None = Field(default=None, min_length=1, max_length=64)
    priority: int | None = Field(default=None, ge=0, le=10_000)
    cost_score: int | None = Field(default=None, ge=0, le=10_000)
    public_order: int | None = Field(default=None, ge=0, le=10_000)

    @model_validator(mode="after")
    def _orchestrator_projection_is_complete(self) -> LegacyProviderProjection:
        values = (self.provider_type, self.priority, self.cost_score)
        if self.orchestrator_order is not None and any(value is None for value in values):
            raise RegistryContractError("legacy orchestrator projection is incomplete")
        if self.orchestrator_order is None and any(value is not None for value in values):
            raise RegistryContractError("legacy orchestrator fields require an order")
        return self


class ProviderDescriptor(StrictRegistryModel):
    """Provider inventory identity with authorization and disclosure evidence."""

    provider_id: Identifier
    display_name: str = Field(min_length=1, max_length=128)
    provider_type: Literal["core", "external", "local_cpu", "local_gpu", "runtime"]
    authorization: ProviderAuthorization
    disclosure: DisclosureRecord
    provenance: ProvenanceRecord
    legacy_projection: LegacyProviderProjection | None = None

    @model_validator(mode="after")
    def _reject_raw_secret_material(self) -> ProviderDescriptor:
        _reject_secret_values(self.model_dump(mode="json"))
        return self


class NativeExtension(StrictRegistryModel):
    """Typed optional native capability without flattening Provider semantics."""

    extension_id: Identifier
    version: str = Field(min_length=1, max_length=32)
    request_fields: tuple[Identifier, ...] = Field(default=(), max_length=64)
    response_fields: tuple[Identifier, ...] = Field(default=(), max_length=64)


class CapabilityManifest(StrictRegistryModel):
    """Attestable native Engine capability facts."""

    context_window: int = Field(ge=0, le=10_000_000)
    modalities: tuple[
        Literal["text", "image", "audio", "video", "embedding"], ...
    ] = Field(min_length=1, max_length=5)
    structured_output: bool
    tool_calling: bool
    function_calling: bool
    native_state: bool
    prompt_cache: bool
    semantic_streaming: bool
    cancellation: bool
    retry: bool
    usage_accounting: bool
    cost_profile: str = Field(min_length=1, max_length=64)
    extensions: tuple[NativeExtension, ...] = Field(default=(), max_length=32)

    @field_validator("modalities")
    @classmethod
    def _modalities_are_unique(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != len(set(value)):
            raise RegistryContractError("modalities must not contain duplicates")
        return value


class EvaluationRecord(StrictRegistryModel):
    """Evaluation state, deliberately separate from authorization and routes."""

    status: EvaluationStatus
    suite_id: Identifier | None = None
    evidence_ref: EvidenceReference | None = None
    evaluated_at: datetime | None = None
    valid_until: datetime | None = None

    @model_validator(mode="after")
    def _passed_evaluation_requires_current_evidence(self) -> EvaluationRecord:
        evidence = (self.suite_id, self.evidence_ref, self.evaluated_at, self.valid_until)
        if self.status is EvaluationStatus.PASSED:
            if any(value is None for value in evidence):
                raise RegistryContractError("passed evaluation requires complete evidence")
            if self.valid_until <= self.evaluated_at:  # type: ignore[operator]
                raise RegistryContractError("evaluation validity window is invalid")
        elif any(value is not None for value in evidence):
            raise RegistryContractError(
                "non-passed evaluation must not carry successful evaluation evidence"
            )
        return self


class RouteEligibility(StrictRegistryModel):
    """Evidence for one route class; controls do not leak across route classes."""

    route: RouteKind
    eligible: bool
    evidence_refs: tuple[EvidenceReference, ...] = Field(default=(), max_length=16)
    delegation_evidence_ref: EvidenceReference | None = None

    @model_validator(mode="after")
    def _route_specific_evidence(self) -> RouteEligibility:
        if self.eligible and not self.evidence_refs:
            raise RegistryContractError("eligible route requires conformance evidence")
        if self.route is RouteKind.AGENT_DELEGATED:
            if self.eligible and self.delegation_evidence_ref is None:
                raise RegistryContractError(
                    "Agent-delegated route requires delegation evidence"
                )
        elif self.delegation_evidence_ref is not None:
            raise RegistryContractError(
                "direct route must not inherit Agent delegation evidence"
            )
        return self


class RollbackTarget(StrictRegistryModel):
    """Operational rollback identity; it performs no rollback by itself."""

    registry_version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    engine_id: Identifier
    adapter_version: str = Field(min_length=1, max_length=64)
    evidence_ref: EvidenceReference


class LegacyEngineProjection(StrictRegistryModel):
    """Compatibility exports replacing the pre-WP-06 hardcoded inventories."""

    capability_matrix_order: int | None = Field(default=None, ge=0, le=100_000)
    executor_adapter: Identifier | None = None
    product_alias: str | None = Field(default=None, min_length=1, max_length=64)


class EngineDescriptor(StrictRegistryModel):
    """Authoritative Engine/model/variant/deployment/capability record."""

    engine_id: Identifier
    provider_id: Identifier
    model_id: Identifier
    variant: str = Field(min_length=1, max_length=128)
    family: Identifier
    adapter_version: str = Field(min_length=1, max_length=64)
    owner_authorization: AuthorizationStatus
    enabled: bool
    deployment_mode: DeploymentMode
    regions: tuple[str, ...] = Field(min_length=1, max_length=32)
    data_egress: bool
    capabilities: CapabilityManifest
    evaluation_status: EvaluationRecord
    approved_routes: tuple[RouteEligibility, ...] = Field(default=(), max_length=8)
    policy_evidence_refs: tuple[EvidenceReference, ...] = Field(default=(), max_length=16)
    credential_installation: CredentialInstallationState
    credential_evidence_ref: EvidenceReference | None = None
    runtime_activation: RuntimeActivationState
    runtime_evidence_ref: EvidenceReference | None = None
    production_admission: ProductionAdmissionState
    production_evidence_ref: EvidenceReference | None = None
    rollback_target: RollbackTarget
    provenance: ProvenanceRecord
    legacy_projection: LegacyEngineProjection | None = None

    @model_validator(mode="after")
    def _states_and_routes_are_consistent(self) -> EngineDescriptor:
        if len(self.regions) != len(set(self.regions)):
            raise RegistryContractError("regions must not contain duplicates")
        routes = [item.route for item in self.approved_routes]
        if len(routes) != len(set(routes)):
            raise RegistryContractError("route eligibility must be unique by route")
        state_evidence = (
            (
                self.credential_installation is CredentialInstallationState.INSTALLED,
                self.credential_evidence_ref,
                "credential installation",
            ),
            (
                self.runtime_activation is RuntimeActivationState.ACTIVE,
                self.runtime_evidence_ref,
                "runtime activation",
            ),
            (
                self.production_admission is ProductionAdmissionState.ADMITTED,
                self.production_evidence_ref,
                "Production admission",
            ),
        )
        for state_requires_evidence, evidence, label in state_evidence:
            if state_requires_evidence and evidence is None:
                raise RegistryContractError(f"{label} requires evidence")
        return self


class NativeField(StrictRegistryModel):
    """One typed native request/response field."""

    name: Identifier
    value: JsonScalar


class NativeRequestEnvelope(StrictRegistryModel):
    """Provider-neutral carriage that preserves typed native extensions."""

    schema_version: Literal["1.0"] = "1.0"
    engine_id: Identifier
    request_id: Identifier
    fields: tuple[NativeField, ...] = Field(default=(), max_length=256)
    extensions: tuple[NativeField, ...] = Field(default=(), max_length=256)


class NativeResponseEnvelope(StrictRegistryModel):
    """Native response carriage with no mandatory semantic rewrite."""

    schema_version: Literal["1.0"] = "1.0"
    engine_id: Identifier
    request_id: Identifier
    fields: tuple[NativeField, ...] = Field(default=(), max_length=256)
    extensions: tuple[NativeField, ...] = Field(default=(), max_length=256)
    usage: tuple[NativeField, ...] = Field(default=(), max_length=64)


class EngineRegistrySnapshot(StrictRegistryModel):
    """One immutable, canonical Engine Registry revision."""

    schema_version: Literal["1.0.0"]
    registry_version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    revision: int = Field(ge=1)
    generated_at: datetime
    previous_digest: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    inventory_authority: Literal["versioned_engine_registry"]
    one_brain: Literal[True]
    providers: tuple[ProviderDescriptor, ...] = Field(max_length=128)
    engines: tuple[EngineDescriptor, ...] = Field(max_length=2048)

    @model_validator(mode="after")
    def _cross_record_integrity(self) -> EngineRegistrySnapshot:
        provider_ids = [item.provider_id for item in self.providers]
        engine_ids = [item.engine_id for item in self.engines]
        engine_keys = [(item.provider_id, item.variant) for item in self.engines]
        for label, values in (
            ("provider_id", provider_ids),
            ("engine_id", engine_ids),
            ("provider/variant", engine_keys),
        ):
            if len(values) != len(set(values)):
                raise RegistryContractError(f"duplicate {label}")
        providers = {item.provider_id: item for item in self.providers}
        for engine in self.engines:
            provider = providers.get(engine.provider_id)
            if provider is None:
                raise RegistryContractError(
                    f"Engine references missing Provider: {engine.provider_id}"
                )
            if engine.owner_authorization is not provider.authorization.status:
                raise RegistryContractError("Engine/Provider authorization contradiction")
            if engine.data_egress is not provider.disclosure.data_egress:
                raise RegistryContractError("Engine/Provider data-egress contradiction")
            if engine.rollback_target.engine_id != engine.engine_id:
                raise RegistryContractError("rollback target Engine mismatch")
        _reject_secret_values(self.model_dump(mode="json"))
        return self


class MutationAction(str, Enum):
    UPSERT_PROVIDER = "upsert_provider"
    UPSERT_ENGINE = "upsert_engine"
    RETIRE_ENGINE = "retire_engine"
    #: Withdraw the record itself, not merely its permission to serve.
    #:
    #: ``RETIRE_ENGINE`` sets ``enabled=False`` and drops the approved routes;
    #: the row stays, which is right for an engine that is out of service but
    #: still part of the fleet's history. It is NOT a deletion, and reading it
    #: as one is how a decommissioned vendor stays in the inventory forever,
    #: listed in every console, indistinguishable from one that is merely off.
    #:
    #: These two are the deletion, and they are deliberately separate verbs so
    #: that the destructive one has to be typed. Nothing is lost by using them:
    #: every revision chains ``previous_digest`` to the one before it, so a
    #: removal is as reconstructible as any other change — it is recorded in
    #: the chain rather than in the surviving row.
    REMOVE_ENGINE = "remove_engine"
    REMOVE_PROVIDER = "remove_provider"


class RegistryMutation(StrictRegistryModel):
    """Authenticated, authorized, audited compare-and-swap mutation request."""

    base_revision: int = Field(ge=1)
    next_registry_version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    action: MutationAction
    actor_identity: str = Field(min_length=1, max_length=128)
    authenticated: Literal[True]
    authorized: Literal[True]
    authorization_transition: Literal["GovernanceMutation"]
    audit_ref: EvidenceReference
    provider: ProviderDescriptor | None = None
    engine: EngineDescriptor | None = None
    retire_engine_id: Identifier | None = None
    remove_engine_id: Identifier | None = None
    remove_provider_id: Identifier | None = None

    @model_validator(mode="after")
    def _one_payload_for_action(self) -> RegistryMutation:
        # Each action names exactly one payload field; every other field must be
        # absent. Spelling it as "which field" rather than as a positional tuple
        # keeps the check readable as the action set grows — the tuple version
        # was already at the length where a misaligned column would validate.
        carries = {
            MutationAction.UPSERT_PROVIDER: "provider",
            MutationAction.UPSERT_ENGINE: "engine",
            MutationAction.RETIRE_ENGINE: "retire_engine_id",
            MutationAction.REMOVE_ENGINE: "remove_engine_id",
            MutationAction.REMOVE_PROVIDER: "remove_provider_id",
        }
        required = carries[self.action]
        for field in carries.values():
            present = getattr(self, field) is not None
            if present is not (field == required):
                raise RegistryContractError("mutation payload does not match action")
        if (
            self.provider is not None
            and self.provider.authorization.status is AuthorizationStatus.AUTHORIZED
            and self.actor_identity != OWNER_IDENTITY
        ):
            raise RegistryContractError("only the Owner may authorize a Provider")
        _reject_secret_values(self.model_dump(mode="json"))
        return self


def _reject_secret_values(value: object) -> None:
    """Reject recognizable raw secret material anywhere in a Registry object."""

    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in {
                "api_key",
                "access_token",
                "client_secret",
                "password",
                "private_key",
                "raw_credential",
            }:
                raise RegistryContractError(f"raw secret field is forbidden: {key}")
            _reject_secret_values(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _reject_secret_values(item)
        return
    if isinstance(value, str) and any(
        pattern.search(value) for pattern in _SECRET_VALUE_PATTERNS
    ):
        raise RegistryContractError("raw secret material is forbidden")


def utc_now() -> datetime:
    """Timezone-aware clock seam for pure mutation result construction."""

    return datetime.now(timezone.utc)


__all__ = [
    "AuthorizationStatus",
    "CapabilityManifest",
    "CredentialInstallationState",
    "DeploymentMode",
    "DisclosureRecord",
    "EngineDescriptor",
    "EngineRegistrySnapshot",
    "EvaluationRecord",
    "EvaluationStatus",
    "LegacyEngineProjection",
    "LegacyProviderProjection",
    "MutationAction",
    "NativeExtension",
    "NativeField",
    "NativeRequestEnvelope",
    "NativeResponseEnvelope",
    "OWNER_IDENTITY",
    "ProductionAdmissionState",
    "ProvenanceRecord",
    "ProviderAuthorization",
    "ProviderDescriptor",
    "REGISTRY_SOURCE",
    "RegistryContractError",
    "RegistryMutation",
    "RollbackTarget",
    "RouteEligibility",
    "RouteKind",
    "RuntimeActivationState",
]
