"""Independent readback must never turn a changed or partial read into OK."""

from __future__ import annotations

import json
from hashlib import sha256

import pytest
from app.cognitive.agents.tool_registry import ReadSourceBinding
from app.cognitive.protocols.tenant_scope import TenantScope
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope
from app.youtab_chat.business_read_postcondition import compare_business_read_postcondition
from app.youtab_chat.schemas import StructuredBusinessRead


def _binding(source_id="primary", origin="https://primary.example", credential="PRIMARY_TOKEN"):
    return ReadSourceBinding(
        source_id=source_id, version="v1", tenant_id="tenant-a",
        workspace_id="workspace-a", origin=origin, credential_env=credential,
        enabled=True, operations={
            "orders.open": {"path_template": "/v1/accounts/{entity_id}/open-orders"},
        },
    )


def _case():
    scope = TenantScope(
        tenant_id="tenant-a", user_id="user-a", session_id="session-a",
        workspace=WorkspaceScope(
            tenant_id="tenant-a", workspace_id="workspace-a", user_id="user-a",
            membership_id="membership-a", membership_generation=1,
            authorization_version=1, workspace_epoch=1,
            workspace_kind=WorkspaceKind.ORGANIZATION,
            capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
        ),
    )
    request = StructuredBusinessRead(
        workspace_id="workspace-a", tool_name="customer.read", source_id="primary",
        source_version="v1", operation_id="orders.open", entity_id="AC-104", language="en",
    )
    observation = {
        "rows": [{"order_id": "O-1", "status": "open", "note": None}],
        "missing_fields": ["note"],
    }
    primary = {
        "observation": observation,
        "source_receipt_sha256": sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest(),
        "verified": False,
    }
    readback = {
        "subject": {
            "tenant_id": "tenant-a", "workspace_id": "workspace-a",
            "source_id": "primary", "source_version": "v1",
            "operation_id": "orders.open", "entity_id": "AC-104",
        },
        "observation": observation,
    }
    return scope, request, _binding(), primary, _binding("oracle", "https://oracle.example", "ORACLE_TOKEN"), readback


def test_independent_readback_matches_exact_subject_rows_and_nulls():
    assert compare_business_read_postcondition(*_case()) == (True, "independent_readback_matches")


def test_portable_key_has_distinct_authority_without_impersonating_a_session():
    scope, request, source, primary, oracle, readback = _case()
    key_scope = scope.model_copy(update={"session_id": None, "customer_key_id": "key-a"})
    assert compare_business_read_postcondition(
        key_scope, request, source, primary, oracle, readback,
    ) == (True, "independent_readback_matches")
    for invalid in (
        key_scope.model_copy(update={"customer_key_id": None}),
        key_scope.model_copy(update={"session_id": "session-a"}),
    ):
        assert compare_business_read_postcondition(
            invalid, request, source, primary, oracle, readback,
        )[0] is False


@pytest.mark.parametrize("fault", [
    "same_source", "same_origin", "same_credential", "wrong_tenant", "revoked",
    "wrong_entity", "wrong_operation", "wrong_version", "wrong_workspace",
    "wrong_row", "omitted_null", "forged_receipt", "malformed_rows", "missing_readback",
    "missing_session", "missing_read_grant", "wrong_scope_user", "stale_oracle_version",
])
def test_unsafe_or_incomplete_read_refuses(fault):
    scope, request, source, primary, oracle, readback = _case()
    if fault == "same_source":
        oracle = _binding()
    elif fault == "same_origin":
        oracle = _binding("oracle", source.origin, "ORACLE_TOKEN")
    elif fault == "same_credential":
        oracle = _binding("oracle", "https://oracle.example", source.credential_env)
    elif fault == "wrong_tenant":
        oracle = oracle.model_copy(update={"tenant_id": "tenant-b"})
    elif fault == "revoked":
        oracle = oracle.model_copy(update={"enabled": False})
    elif fault == "wrong_entity":
        readback["subject"]["entity_id"] = "AC-105"
    elif fault == "wrong_operation":
        readback["subject"]["operation_id"] = "account.read"
    elif fault == "wrong_version":
        readback["subject"]["source_version"] = "v0"
    elif fault == "wrong_workspace":
        readback["subject"]["workspace_id"] = "workspace-b"
    elif fault == "wrong_row":
        readback["observation"] = {"rows": [{"order_id": "O-2"}], "missing_fields": []}
    elif fault == "omitted_null":
        primary["observation"] = {"rows": primary["observation"]["rows"], "missing_fields": []}
    elif fault == "forged_receipt":
        primary["source_receipt_sha256"] = "0" * 64
    elif fault == "malformed_rows":
        primary["observation"] = {"rows": ["wrong"], "missing_fields": []}
    elif fault == "missing_readback":
        readback = None
    elif fault == "missing_session":
        scope = scope.model_copy(update={"session_id": None})
    elif fault == "missing_read_grant":
        scope = scope.model_copy(update={"workspace": scope.workspace.model_copy(update={"capabilities": frozenset()})})
    elif fault == "wrong_scope_user":
        scope = scope.model_copy(update={"workspace": scope.workspace.model_copy(update={"user_id": "user-b"})})
    elif fault == "stale_oracle_version":
        oracle = oracle.model_copy(update={"version": "v0"})
    assert compare_business_read_postcondition(scope, request, source, primary, oracle, readback)[0] is False



def test_public_ecb_independence_still_needs_two_hosts_formats_and_matching_observations():
    from tests.cognitive.test_registered_read_source import public_ecb_source
    scope,request,_,primary,_,readback=_case()
    source=ReadSourceBinding.model_validate(public_ecb_source(source_id="primary",tenant_id="tenant-a"))
    oracle=ReadSourceBinding.model_validate(public_ecb_source("ecb_usd_csv",source_id="oracle",tenant_id="tenant-a"))
    request=request.model_copy(update={"operation_id":"finance.ecb-latest","entity_id":None})
    readback["subject"].update(operation_id="finance.ecb-latest",entity_id=None)
    assert compare_business_read_postcondition(scope,request,source,primary,oracle,readback)==(True,"independent_readback_matches")
    assert compare_business_read_postcondition(scope,request,source,primary,source,readback)[0] is False
    changed={**readback,"observation":{"rows":[{"rate":"made-up"}],"missing_fields":[]}}
    assert compare_business_read_postcondition(scope,request,source,primary,oracle,changed)==(False,"independent_readback_mismatch")
