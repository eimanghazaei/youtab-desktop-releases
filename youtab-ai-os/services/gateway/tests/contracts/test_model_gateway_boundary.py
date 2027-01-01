"""Validate the P1-S5 boundary, exact registry, and fail-closed source auditor.

The two Roadmap-named conformance tests are truthful transition tests.  On the
current baseline they report XFAIL when PG-14 remains blocked; they never turn
a known direct ingress into a fabricated PASS.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.contracts.conformance import audit_repository
from app.contracts.evidence import VerdictStatus
from app.contracts.model_gateway import (
    CONFORMANCE_OBLIGATIONS,
    MODEL_GATEWAY_BOUNDARY,
    GatewayDecisionStatus,
    GatewayOperation,
    ModelGatewayDecision,
    ModelGatewayExecutionEnvelope,
    ModelGatewayRequest,
    obligation_by_test_name,
    validate_conformance_registry,
)
from pydantic import ValidationError

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
EXPECTED_TEST_NAMES = (
    "test_no_ai_consumer_imports_provider_sdk",
    "test_no_ui_contract_contains_provider_id",
    "test_no_agent_contract_contains_engine_binding",
    "test_no_workflow_definition_contains_vendor_binding",
    "test_no_business_module_contains_vendor_binding",
    "test_no_domain_pack_contains_physical_engine_binding",
    "test_memory_embedding_space_is_versioned",
    "test_memory_record_survives_embedding_model_replacement",
    "test_reranker_profile_is_replaceable",
    "test_runtime_adapter_conformance",
    "test_executor_adapter_conformance",
    "test_hardware_profile_is_configuration_only",
    "test_quantization_variant_requires_independent_eval",
    "test_fallback_preserves_capability_and_privacy_floors",
    "test_provider_change_does_not_change_chat_contract",
    "test_runtime_change_does_not_change_agent_contract",
    "test_hardware_change_does_not_change_workflow_contract",
    "test_quantization_change_does_not_change_memory_contract",
    "test_model_gateway_is_only_ai_execution_ingress",
    "test_promotion_is_scoped_expiring_and_revocable",
    "test_regression_quarantines_execution_profile",
    "test_offline_snapshot_is_not_model_bound",
    "test_public_events_do_not_expose_provider_shapes",
    "test_agent_recovery_does_not_require_original_model",
    "test_workflow_recovery_does_not_require_original_runtime",
    "test_business_schema_is_engine_neutral",
    "test_capability_manifest_is_evidence_bound",
    "test_router_selects_only_from_permitted_set",
)


def _request() -> ModelGatewayRequest:
    """Return one canonical provider-neutral request."""

    return ModelGatewayRequest(
        request_id="request:0001",
        operation=GatewayOperation.EXECUTE,
        tenant_id="tenant-a",
        actor_id="actor-a",
        trace_id="trace-0001",
        capability="chat.reasoning",
        execution_level="L2",
        input_modalities=("text",),
        required_features=("streaming", "tool-use"),
        routing_policy_ref="policy://routing/default",
        privacy_policy_ref="policy://privacy/tenant-a",
        budget_ref="budget://request/0001",
        payload_contract_ref="contract://chat-message/1.0",
        idempotency_key="idempotency:0001",
    )


def _write_gateway_app(root: Path, source: str, relative: str = "main.py") -> None:
    """Create a bounded synthetic gateway tree for AST-auditor tests."""

    target = root / "services" / "gateway" / "app" / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")


def test_exact_28_conformance_obligations_are_registered() -> None:
    """Protect every §16D test name and its stable sequential identity."""

    validate_conformance_registry()
    assert tuple(item.test_name for item in CONFORMANCE_OBLIGATIONS) == EXPECTED_TEST_NAMES
    assert tuple(item.obligation_id for item in CONFORMANCE_OBLIGATIONS) == tuple(
        f"R3-CONF-{number:02d}" for number in range(1, 29)
    )
    assert obligation_by_test_name(EXPECTED_TEST_NAMES[18]).owners == ("WP-C2-A",)


def test_public_boundary_is_provider_neutral_and_non_executable() -> None:
    """Public schemas contain policy identities, never physical engine choices."""

    schema_text = json.dumps(
        {
            "request": ModelGatewayRequest.model_json_schema(),
            "decision": ModelGatewayDecision.model_json_schema(),
            "envelope": ModelGatewayExecutionEnvelope.model_json_schema(),
        },
        sort_keys=True,
    ).lower()
    forbidden_properties = (
        '"hardware_profile"',
        '"model_id"',
        '"provider_id"',
        '"quantization_variant"',
        '"runtime_adapter_instance"',
        '"vendor_id"',
    )
    assert all(item not in schema_text for item in forbidden_properties)
    assert MODEL_GATEWAY_BOUNDARY.sole_execution_ingress_required
    assert not MODEL_GATEWAY_BOUNDARY.grants_execution_authority
    assert not MODEL_GATEWAY_BOUNDARY.production_enabled


def test_gateway_selection_requires_evidence_and_request_binding() -> None:
    """Selected decisions need evidence and cannot be replayed onto another request."""

    request = _request()
    with pytest.raises(ValidationError, match="requires evidence"):
        ModelGatewayDecision(
            decision_id="decision:0001",
            request_id=request.request_id,
            status=GatewayDecisionStatus.SELECTED,
            logical_profile_ref="profile://reasoning/default",
            reason_codes=("CAPABILITY_MATCH",),
        )

    decision = ModelGatewayDecision(
        decision_id="decision:0001",
        request_id=request.request_id,
        status=GatewayDecisionStatus.SELECTED,
        logical_profile_ref="profile://reasoning/default",
        reason_codes=("CAPABILITY_MATCH",),
        evidence_ref_ids=("evidence://admission/0001",),
    )
    envelope = ModelGatewayExecutionEnvelope(
        request=request,
        decision=decision,
        input_ref="artifact://input/0001",
        output_contract_ref="contract://token-frame/1.0",
    )
    assert not envelope.grants_effect_authority

    mismatched = decision.model_copy(update={"request_id": "request:9999"})
    with pytest.raises(ValidationError, match="request_id mismatch"):
        ModelGatewayExecutionEnvelope(
            request=request,
            decision=mismatched,
            input_ref="artifact://input/0001",
            output_contract_ref="contract://token-frame/1.0",
        )


def test_ast_auditor_ignores_comments_strings_and_adapter_imports(
    tmp_path: Path,
) -> None:
    """Avoid grep-style false positives while preserving explicit adapter isolation."""

    _write_gateway_app(
        tmp_path,
        '''"""The string provider.chat() is documentation, not execution."""\nVALUE = "openai"\n''',
    )
    _write_gateway_app(
        tmp_path,
        "import openai\n",
        relative="providers/openai_adapter.py",
    )
    audit = audit_repository(tmp_path)
    assert audit.provider_import_status is VerdictStatus.PASS
    assert audit.sole_ingress_status is VerdictStatus.PASS


def test_ast_auditor_fails_closed_on_direct_routes_and_syntax(tmp_path: Path) -> None:
    """Detect direct execution and make unreadable source block conformance."""

    _write_gateway_app(
        tmp_path,
        """
from fastapi import FastAPI

app = FastAPI()

@app.post("/v1/chat")
async def chat(provider):
    return await provider.chat("hello")
""",
    )
    _write_gateway_app(tmp_path, "def broken(:\n", relative="broken.py")
    audit = audit_repository(tmp_path)
    assert audit.sole_ingress_status is VerdictStatus.BLOCKED
    assert audit.direct_execution_ingresses[0].route == "/v1/chat"
    assert audit.syntax_failures[0].finding_type == "syntax_failure"


def test_auditor_is_deterministic_and_allows_the_declared_gateway(
    tmp_path: Path,
) -> None:
    """The same tree has one digest and the boundary itself is not self-rejected."""

    _write_gateway_app(
        tmp_path,
        """
from fastapi import APIRouter

router = APIRouter(prefix="/v1/model-gateway")

@router.post("/execute")
async def execute(executor):
    return await executor.execute()
""",
    )
    first = audit_repository(tmp_path)
    second = audit_repository(tmp_path)
    assert first == second
    assert first.audit_sha256 == second.audit_sha256
    assert first.sole_ingress_status is VerdictStatus.PASS


def test_no_ai_consumer_imports_provider_sdk() -> None:
    """Run the exact §16D import audit without hiding a blocked repository."""

    audit = audit_repository(REPOSITORY_ROOT)
    if audit.provider_import_status is VerdictStatus.BLOCKED:
        paths = sorted({item.path for item in audit.provider_sdk_imports})
        pytest.xfail(f"PG-14 BLOCKED by provider imports: {paths}; audit={audit.audit_sha256}")
    assert not audit.provider_sdk_imports
    assert not audit.syntax_failures


def test_model_gateway_is_only_ai_execution_ingress() -> None:
    """Run the exact §16D ingress audit; known bypasses remain explicit XFAIL."""

    audit = audit_repository(REPOSITORY_ROOT)
    if audit.sole_ingress_status is VerdictStatus.BLOCKED:
        routes = sorted({item.route for item in audit.direct_execution_ingresses if item.route})
        # These baseline facts prevent an empty or unrelated XFAIL from being
        # mistaken for the known PG-14 transition state.
        assert "/v1/chat" in routes
        assert "/v1/stream/chat" in routes
        pytest.xfail(f"PG-14 BLOCKED by direct ingresses: {routes}; audit={audit.audit_sha256}")
    assert not audit.direct_execution_ingresses
    assert not audit.syntax_failures
