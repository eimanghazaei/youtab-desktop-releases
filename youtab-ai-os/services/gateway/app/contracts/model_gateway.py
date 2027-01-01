"""Model Gateway boundary and exact R3 conformance-obligation registry.

P1-S5 defines the boundary; it does not connect an engine or pretend that the
current repository already conforms.  The registry below is a lossless machine-
readable projection of the 28 obligations in Register R5 §16D.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GatewayOperation(StrEnum):
    """Provider-neutral operations exposed by the architectural boundary."""

    RESOLVE = "resolve"
    EXECUTE = "execute"
    STREAM = "stream"


class GatewayDecisionStatus(StrEnum):
    """Fail-closed admission states; absence is never interpreted as selected."""

    SELECTED = "SELECTED"
    BLOCKED = "BLOCKED"


class ModelGatewayRequest(BaseModel):
    """Logical capability request that cannot carry a physical engine binding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["model-gateway-request/1.0"] = "model-gateway-request/1.0"
    request_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$")
    operation: GatewayOperation
    tenant_id: str = Field(min_length=3, max_length=128)
    actor_id: str = Field(min_length=3, max_length=128)
    trace_id: str = Field(min_length=8, max_length=128)
    capability: str = Field(pattern=r"^[a-z][a-z0-9._-]{2,127}$")
    execution_level: str = Field(pattern=r"^L[0-5]$")
    input_modalities: tuple[str, ...] = ("text",)
    required_features: tuple[str, ...] = ()
    routing_policy_ref: str = Field(min_length=3, max_length=256)
    privacy_policy_ref: str = Field(min_length=3, max_length=256)
    budget_ref: str = Field(min_length=3, max_length=256)
    payload_contract_ref: str = Field(min_length=3, max_length=256)
    idempotency_key: str = Field(min_length=8, max_length=256)

    @model_validator(mode="after")
    def enforce_canonical_sets(self) -> Self:
        """Make semantically identical requests serialize identically."""

        for field_name, values in (
            ("input_modalities", self.input_modalities),
            ("required_features", self.required_features),
        ):
            if not values and field_name == "input_modalities":
                raise ValueError("at least one input modality is required")
            if values != tuple(sorted(set(values))):
                raise ValueError(f"{field_name} must be unique and lexically ordered")
        return self


class ModelGatewayDecision(BaseModel):
    """Auditable logical selection result with no provider-shaped output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["model-gateway-decision/1.0"] = "model-gateway-decision/1.0"
    decision_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$")
    request_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$")
    status: GatewayDecisionStatus
    logical_profile_ref: str | None = Field(default=None, max_length=256)
    reason_codes: tuple[str, ...] = Field(min_length=1)
    evidence_ref_ids: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()

    @model_validator(mode="after")
    def enforce_decision_truth(self) -> Self:
        """Forbid selected-without-evidence and blocked-without-cause states."""

        for field_name, values in (
            ("reason_codes", self.reason_codes),
            ("evidence_ref_ids", self.evidence_ref_ids),
            ("blockers", self.blockers),
        ):
            if values != tuple(sorted(set(values))):
                raise ValueError(f"{field_name} must be unique and lexically ordered")
        if self.status is GatewayDecisionStatus.SELECTED:
            if self.logical_profile_ref is None:
                raise ValueError("SELECTED requires a logical profile reference")
            if not self.evidence_ref_ids:
                raise ValueError("SELECTED requires evidence")
            if self.blockers:
                raise ValueError("SELECTED cannot carry blockers")
        else:
            if self.logical_profile_ref is not None:
                raise ValueError("BLOCKED cannot expose a selected profile")
            if not self.blockers:
                raise ValueError("BLOCKED requires an explicit blocker")
        return self


class ModelGatewayExecutionEnvelope(BaseModel):
    """Binds request, decision, and contracts without granting execution authority."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["model-gateway-envelope/1.0"] = "model-gateway-envelope/1.0"
    request: ModelGatewayRequest
    decision: ModelGatewayDecision
    input_ref: str = Field(min_length=3, max_length=512)
    output_contract_ref: str = Field(min_length=3, max_length=256)
    grants_effect_authority: Literal[False] = False

    @model_validator(mode="after")
    def bind_decision_to_request(self) -> Self:
        """Reject replay or substitution across request identities."""

        if self.request.request_id != self.decision.request_id:
            raise ValueError("Gateway decision request_id mismatch")
        if self.decision.status is not GatewayDecisionStatus.SELECTED:
            raise ValueError("execution envelope requires a selected decision")
        return self


class ConformanceObligation(BaseModel):
    """One exact named test and the Roadmap owners that must close it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    obligation_id: str = Field(pattern=r"^R3-CONF-[0-9]{2}$")
    test_name: str = Field(pattern=r"^test_[a-z0-9_]{3,160}$")
    owners: tuple[str, ...] = Field(min_length=1)
    gates: tuple[str, ...] = Field(min_length=1)
    evidence_required: str = Field(min_length=8, max_length=256)

    @model_validator(mode="after")
    def enforce_unique_owner_and_gate_lists(self) -> Self:
        """Reject ambiguous duplicate ownership or Gate declarations."""

        if len(set(self.owners)) != len(self.owners):
            raise ValueError("obligation owners must be unique")
        if len(set(self.gates)) != len(self.gates):
            raise ValueError("obligation Gates must be unique")
        return self


def _obligation(
    number: int,
    test_name: str,
    owners: tuple[str, ...],
    gates: tuple[str, ...],
    evidence_required: str,
) -> ConformanceObligation:
    """Build one immutable registry row with a stable sequential identity."""

    return ConformanceObligation(
        obligation_id=f"R3-CONF-{number:02d}",
        test_name=test_name,
        owners=owners,
        gates=gates,
        evidence_required=evidence_required,
    )


# Keep source order identical to Register R5 §16D.  Sequential IDs make a
# deletion or insertion observable instead of silently renumbering evidence.
CONFORMANCE_OBLIGATIONS: tuple[ConformanceObligation, ...] = (
    _obligation(
        1,
        "test_no_ai_consumer_imports_provider_sdk",
        ("WP-C2-A",),
        ("PG-14",),
        "repository AST import audit",
    ),
    _obligation(
        2,
        "test_no_ui_contract_contains_provider_id",
        ("WP-A09-06",),
        ("PG-16",),
        "public UI schema audit",
    ),
    _obligation(
        3,
        "test_no_agent_contract_contains_engine_binding",
        ("WP-G-03",),
        ("PRG-14",),
        "Agent contract substitution test",
    ),
    _obligation(
        4,
        "test_no_workflow_definition_contains_vendor_binding",
        ("WP-C-01", "WP-G-04"),
        ("PRG-14",),
        "Workflow definition substitution test",
    ),
    _obligation(
        5,
        "test_no_business_module_contains_vendor_binding",
        ("WP-F-09",),
        ("PRG-14",),
        "business module AST and schema audit",
    ),
    _obligation(
        6,
        "test_no_domain_pack_contains_physical_engine_binding",
        ("WP-ENG-*-VER",),
        ("PRG-13",),
        "domain-pack physical-binding audit",
    ),
    _obligation(
        7,
        "test_memory_embedding_space_is_versioned",
        ("WP-L2-03", "WP-MIG-EMBED"),
        ("PRG-16",),
        "versioned embedding-space evidence",
    ),
    _obligation(
        8,
        "test_memory_record_survives_embedding_model_replacement",
        ("WP-MIG-EMBED",),
        ("PRG-16",),
        "replacement migration and recovery run",
    ),
    _obligation(
        9,
        "test_reranker_profile_is_replaceable",
        ("WP-MIG-RERANK",),
        ("PRG-16",),
        "reranker replacement evidence",
    ),
    _obligation(
        10,
        "test_runtime_adapter_conformance",
        ("WP-GP-RUNTIME",),
        ("PRG-14",),
        "runtime adapter conformance suite",
    ),
    _obligation(
        11,
        "test_executor_adapter_conformance",
        ("WP-A09-03",),
        ("PRG-14",),
        "executor adapter conformance suite",
    ),
    _obligation(
        12,
        "test_hardware_profile_is_configuration_only",
        ("WP-GP-HW",),
        ("PRG-14",),
        "hardware substitution and schema audit",
    ),
    _obligation(
        13,
        "test_quantization_variant_requires_independent_eval",
        ("WP-GP-QUANT", "WP-MIG-QUANT"),
        ("PRG-15",),
        "independent quantization evaluation",
    ),
    _obligation(
        14,
        "test_fallback_preserves_capability_and_privacy_floors",
        ("WP-A09-05", "WP-GP-FALLBACK"),
        ("PRG-15",),
        "negative fallback-policy evaluation",
    ),
    _obligation(
        15,
        "test_provider_change_does_not_change_chat_contract",
        ("WP-A09-PROOF-CLOUD", "WP-MIG-PROVIDER"),
        ("PRG-14",),
        "Chat contract provider substitution",
    ),
    _obligation(
        16,
        "test_runtime_change_does_not_change_agent_contract",
        ("WP-G-03", "WP-MIG-RUNTIME"),
        ("PRG-14",),
        "Agent runtime substitution",
    ),
    _obligation(
        17,
        "test_hardware_change_does_not_change_workflow_contract",
        ("WP-C-10", "WP-MIG-HW"),
        ("PRG-14",),
        "Workflow hardware substitution",
    ),
    _obligation(
        18,
        "test_quantization_change_does_not_change_memory_contract",
        ("WP-MIG-QUANT",),
        ("PRG-16",),
        "Memory quantization substitution",
    ),
    _obligation(
        19,
        "test_model_gateway_is_only_ai_execution_ingress",
        ("WP-C2-A",),
        ("PG-14",),
        "repository route and call-graph audit",
    ),
    _obligation(
        20,
        "test_promotion_is_scoped_expiring_and_revocable",
        ("WP-GP-PROMO",),
        ("PRG-15",),
        "promotion lifecycle negative tests",
    ),
    _obligation(
        21,
        "test_regression_quarantines_execution_profile",
        ("WP-GP-EXEC",),
        ("PRG-15",),
        "regression quarantine run evidence",
    ),
    _obligation(
        22,
        "test_offline_snapshot_is_not_model_bound",
        ("WP-OFF-01", "WP-OFF-04", "WP-MIG-OFFLINE"),
        ("PRG-17",),
        "Offline snapshot substitution test",
    ),
    _obligation(
        23,
        "test_public_events_do_not_expose_provider_shapes",
        ("WP-A09-06", "WP-F-03"),
        ("PG-16",),
        "public-event schema audit",
    ),
    _obligation(
        24,
        "test_agent_recovery_does_not_require_original_model",
        ("WP-G-03",),
        ("PRG-14",),
        "Agent checkpoint recovery run",
    ),
    _obligation(
        25,
        "test_workflow_recovery_does_not_require_original_runtime",
        ("WP-C-04", "WP-G-04"),
        ("PRG-14",),
        "Workflow checkpoint recovery run",
    ),
    _obligation(
        26,
        "test_business_schema_is_engine_neutral",
        ("WP-F-09", "WP-MIG-HW"),
        ("PRG-14",),
        "business schema neutrality audit",
    ),
    _obligation(
        27,
        "test_capability_manifest_is_evidence_bound",
        ("WP-GP-CAPMAN",),
        ("PRG-15",),
        "capability evidence-chain verification",
    ),
    _obligation(
        28,
        "test_router_selects_only_from_permitted_set",
        ("WP-A09-04", "WP-GP-ROUTE"),
        ("PG-11",),
        "negative permitted-set routing test",
    ),
)


class ModelGatewayBoundaryContract(BaseModel):
    """Provider-neutral architectural boundary; never an execution adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_id: str = Field(default="MODEL-GATEWAY-INGRESS", pattern=r"^MODEL-GATEWAY-INGRESS$")
    version: str = Field(default="1.0.0", pattern=r"^1\.0\.0$")
    public_entrypoint: Literal["/v1/model-gateway"] = "/v1/model-gateway"
    public_operations: tuple[GatewayOperation, ...] = tuple(GatewayOperation)
    request_contract: Literal["model-gateway-request/1.0"] = "model-gateway-request/1.0"
    decision_contract: Literal["model-gateway-decision/1.0"] = "model-gateway-decision/1.0"
    execution_envelope_contract: Literal["model-gateway-envelope/1.0"] = (
        "model-gateway-envelope/1.0"
    )
    required_context: tuple[str, ...] = (
        "tenant_id",
        "actor_id",
        "capability_request",
        "routing_policy_ref",
        "privacy_policy_ref",
        "budget_ref",
        "trace_id",
    )
    prohibited_consumer_bindings: tuple[str, ...] = (
        "provider_sdk",
        "provider_id",
        "physical_engine_id",
        "runtime_adapter_instance",
        "hardware_profile",
        "quantization_variant",
    )
    sole_execution_ingress_required: bool = True
    tenant_isolation_required: bool = True
    policy_evidence_required: bool = True
    adapter_visibility: Literal["internal-only"] = "internal-only"
    grants_execution_authority: bool = False
    production_enabled: bool = False


MODEL_GATEWAY_BOUNDARY = ModelGatewayBoundaryContract()


def obligation_by_test_name(test_name: str) -> ConformanceObligation:
    """Resolve an exact registered test name or fail without a fallback."""

    matches = [item for item in CONFORMANCE_OBLIGATIONS if item.test_name == test_name]
    if len(matches) != 1:
        raise KeyError(f"unknown or duplicate conformance test: {test_name}")
    return matches[0]


def validate_conformance_registry() -> None:
    """Prove the registry contains exactly 28 stable unique definitions."""

    if len(CONFORMANCE_OBLIGATIONS) != 28:
        raise ValueError("the R3 conformance registry must contain exactly 28 obligations")
    expected_ids = tuple(f"R3-CONF-{number:02d}" for number in range(1, 29))
    actual_ids = tuple(item.obligation_id for item in CONFORMANCE_OBLIGATIONS)
    if actual_ids != expected_ids:
        raise ValueError("conformance obligation IDs must be stable and sequential")
    names = tuple(item.test_name for item in CONFORMANCE_OBLIGATIONS)
    if len(set(names)) != 28:
        raise ValueError("conformance test names must be unique")


validate_conformance_registry()


__all__ = [
    "CONFORMANCE_OBLIGATIONS",
    "MODEL_GATEWAY_BOUNDARY",
    "ConformanceObligation",
    "GatewayDecisionStatus",
    "GatewayOperation",
    "ModelGatewayBoundaryContract",
    "ModelGatewayDecision",
    "ModelGatewayExecutionEnvelope",
    "ModelGatewayRequest",
    "obligation_by_test_name",
    "validate_conformance_registry",
]
