"""Fail-closed source facts in the existing tenant tool catalogue."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest
from app.agents.tools.models import ToolCall, ToolOutcomeStatus
from app.agents.tools.registry import ToolHandlerRegistry, register_read_source
from app.cognitive.agents.executor import ToolExecutor
from app.cognitive.agents.models import ToolACL, ToolCategory, ToolRegistration
from app.cognitive.agents.tool_registry import (
    ReadSourceBinding,
    ReadSourceRefused,
    get_read_source_in_session,
    insert_tool_in_session,
)
from app.cognitive.protocols.tenant_scope import TenantScope
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope
from pydantic import ValidationError


def _source(**changes: object) -> dict:
    value = {
        "source_id": "owned-source",
        "version": "v1",
        "tenant_id": "tenant-a",
        "workspace_id": "workspace-a",
        "origin": "https://source.example:8443",
        "credential_env": "OWNED_SOURCE_TOKEN",
        "enabled": True,
        "operations": {
            "account.read": {"path_template": "/v1/accounts/{entity_id}"},
            "stock.reorder": {"path_template": "/v1/stock/reorder"},
        },
    }
    value.update(changes)
    return value


def _scope(*, tenant: str = "tenant-a", workspace: str = "workspace-a",
           capabilities: frozenset[WorkspaceCapability] | None = None) -> TenantScope:
    return TenantScope(
        tenant_id=tenant,
        user_id="user-a",
        workspace=WorkspaceScope(
            tenant_id=tenant,
            user_id="user-a",
            workspace_id=workspace,
            membership_id="membership-a",
            membership_generation=1,
            authorization_version=1,
            workspace_epoch=1,
            workspace_kind=WorkspaceKind.ORGANIZATION,
            capabilities=capabilities if capabilities is not None
            else frozenset({WorkspaceCapability.READ_CONTENT}),
        ),
    )


def _tool(source: dict) -> ToolRegistration:
    return ToolRegistration(
        tool_id="owned-source-tool",
        tenant_id="tenant-a",
        tool_name="business.read",
        category=ToolCategory.NETWORK,
        description="Read one authorized business record.",
        metadata={"read_source": source},
    )


def _db(source: dict) -> MagicMock:
    db = MagicMock()
    row = MagicMock()
    row.tool_id = "owned-source-tool"
    row.tenant_id = "tenant-a"
    row.tool_name = "business.read"
    row.category = ToolCategory.NETWORK.value
    row.sandbox_default = True
    row.risk_class = "medium"
    row.description = "Read one authorized business record."
    row.metadata_ = {"read_source": source}
    db.query.return_value.filter.return_value.one_or_none.return_value = row
    return db


def test_registered_source_admits_only_scoped_read_with_live_credential(monkeypatch) -> None:
    monkeypatch.setenv("OWNED_SOURCE_TOKEN", "test-only-secret")
    db = _db(_source())
    source = get_read_source_in_session(
        db, scope=_scope(), tool_name="business.read", version="v1"
    )
    assert source.path_for("account.read", "AC-104") == "/v1/accounts/AC-104"
    assert source.path_for("stock.reorder", None) == "/v1/stock/reorder"
    assert "test-only-secret" not in source.model_dump_json()
    for operation, entity in (
        ("account.delete", "AC-104"),
        ("account.read", ".."),
        ("account.read", "AC%2F104"),
        ("account.read", None),
        ("stock.reorder", "AC-104"),
    ):
        with pytest.raises(ReadSourceRefused):
            source.path_for(operation, entity)


@pytest.mark.parametrize("change", [
    {"origin": "http://source.example"},
    {"origin": "https://user:pass@source.example"},
    {"origin": "https://source.example/other"},
    {"origin": "https://source.example?url=internal"},
    {"credential_env": "sk-test-only-secret"},
    {"version": "v1\nforged"},
    {"operations": {"account.read": {"path_template": "/v1/../private"}}},
    {"operations": {"account.read": {"path_template": "https://other.example"}}},
    {"operations": {"account.read": {"path_template": "/v1/{entity_id}?x=1"}}},
    {"api_key": "test-only-secret"},
])
def test_invalid_source_contract_refused_before_catalog_write(change: dict) -> None:
    db = MagicMock()
    with pytest.raises(ReadSourceRefused):
        insert_tool_in_session(db, scope=_scope(), tool=_tool(_source(**change)))
    db.add.assert_not_called()


def test_catalog_write_stores_reference_only() -> None:
    db = MagicMock()
    insert_tool_in_session(db, scope=_scope(), tool=_tool(_source()))
    row = db.add.call_args_list[0].args[0]
    assert row.metadata_["read_source"]["credential_env"] == "OWNED_SOURCE_TOKEN"
    assert "api_key" not in row.metadata_["read_source"]


def test_current_scope_version_revocation_and_credential_are_checked(monkeypatch) -> None:
    monkeypatch.setenv("OWNED_SOURCE_TOKEN", "test-only-secret")
    db = _db(_source())
    def load(scope: TenantScope = _scope(), version: str = "v1") -> ReadSourceBinding:
        return get_read_source_in_session(
            db, scope=scope, tool_name="business.read", version=version
        )

    assert load().version == "v1"
    for scope, version in [
        (_scope(tenant="tenant-b"), "v1"),
        (_scope(workspace="workspace-b"), "v1"),
        (_scope(capabilities=frozenset()), "v1"),
        (_scope(), "v2"),
    ]:
        with pytest.raises(ReadSourceRefused):
            load(scope, version)
    db.query.return_value.filter.return_value.one_or_none.return_value.metadata_ = {
        "read_source": _source(enabled=False)
    }
    with pytest.raises(ReadSourceRefused, match="revoked"):
        load()
    db.query.return_value.filter.return_value.one_or_none.return_value.metadata_ = {
        "read_source": _source()
    }
    monkeypatch.delenv("OWNED_SOURCE_TOKEN")
    with pytest.raises(ReadSourceRefused, match="credential_unavailable"):
        load()
    db.query.return_value.filter.return_value.one_or_none.return_value.metadata_ = {
        "read_source": _source(version="v2", credential_env="NEW_SOURCE_TOKEN")
    }
    monkeypatch.setenv("NEW_SOURCE_TOKEN", "rotated-test-secret")
    with pytest.raises(ReadSourceRefused, match="version_mismatch"):
        load()
    assert load(version="v2").credential_env == "NEW_SOURCE_TOKEN"


def test_unknown_or_malformed_catalog_row_refuses(monkeypatch) -> None:
    monkeypatch.setenv("OWNED_SOURCE_TOKEN", "test-only-secret")
    db = _db(_source())
    db.query.return_value.filter.return_value.one_or_none.return_value = None
    with pytest.raises(ReadSourceRefused, match="not_registered"):
        get_read_source_in_session(db, scope=_scope(), tool_name="business.read", version="v1")
    db = _db(_source(origin="http://unsafe.example"))
    with pytest.raises(ReadSourceRefused, match="metadata_invalid"):
        get_read_source_in_session(db, scope=_scope(), tool_name="business.read", version="v1")


def test_raw_contract_validation_rejects_secret_value() -> None:
    with pytest.raises(ValidationError):
        ReadSourceBinding.model_validate(_source(credential_env="Bearer test-only-secret"))


def test_registered_tool_executes_only_current_scoped_reads(monkeypatch) -> None:
    monkeypatch.setenv("OWNED_SOURCE_TOKEN", "test-only-secret")
    db = _db(_source())

    @contextmanager
    def factory():
        yield db

    observed: list[tuple[str, str]] = []
    receipt_mode = "valid"

    async def reader(source: ReadSourceBinding, path: str, credential: str) -> dict:
        assert source.origin == "https://source.example:8443"
        assert credential == "test-only-secret"
        observed.append((source.version, path))
        row = {"rows": [{"account_id": "AC-104"}], "missing_fields": []}
        digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        result = {"observation": row, "source_receipt_sha256": digest, "verified": False}
        if receipt_mode == "forged_success":
            result["task_verified"] = True
        elif receipt_mode == "wrong_digest":
            result["source_receipt_sha256"] = "0" * 64
        return result

    registry = ToolHandlerRegistry()
    register_read_source(
        registry, db_factory=factory, scope=_scope(), tool_name="business.read",
        version="v1", reader=reader,
    )
    descriptor = registry.get("business.read").descriptor
    assert descriptor.egress.allowed_destinations == frozenset({"source.example:8443"})
    acl = ToolACL(allowed_tools=("business.read",), network_egress_allowed=True)

    async def boundary(ctx, handler):
        return await handler(ctx)

    executor = ToolExecutor(registry=registry, network_boundary=boundary)

    async def call(operation: str = "account.read", entity: str | None = "AC-104",
                   *, scope: TenantScope | None = None, extra: dict | None = None,
                   key: str | None = None):
        return await executor.execute(
            ToolCall(tool_name="business.read", arguments={
                "operation_id": operation, "entity_id": entity, **(extra or {})
            }, idempotency_key=key),
            scope=scope or _scope(), acl=acl,
        )

    outcome = asyncio.run(call())
    assert outcome.status is ToolOutcomeStatus.OK
    assert outcome.result["verified"] is False
    assert observed == [("v1", "/v1/accounts/AC-104")]
    for mode in ("forged_success", "wrong_digest"):
        receipt_mode = mode
        refused = asyncio.run(call())
        assert not refused.ok and refused.result is None
    receipt_mode = "valid"
    stale_replay = asyncio.run(call(key="cached-read"))
    assert stale_replay.status is ToolOutcomeStatus.DENIED
    assert stale_replay.result is None
    for operation, entity, extra, scope in [
        ("account.delete", "AC-104", {}, _scope()),
        ("account.read", "AC-104", {"url": "https://other.example"}, _scope()),
        ("account.read", "AC-104", {}, _scope(tenant="tenant-b")),
        ("account.read", "AC-104", {}, _scope(workspace="workspace-b")),
    ]:
        denied = asyncio.run(call(operation, entity, extra=extra, scope=scope))
        assert not denied.ok and denied.result is None
    assert len(observed) == 3

    db.query.return_value.filter.return_value.one_or_none.return_value.metadata_ = {
        "read_source": _source(enabled=False)
    }
    revoked = asyncio.run(call())
    assert not revoked.ok and revoked.result is None
    db.query.return_value.filter.return_value.one_or_none.return_value.metadata_ = {
        "read_source": _source(version="v2", credential_env="NEW_SOURCE_TOKEN")
    }
    rotated = asyncio.run(call())
    assert not rotated.ok and rotated.result is None
    assert len(observed) == 3


def test_network_registration_without_enforcing_boundary_stays_closed(monkeypatch) -> None:
    monkeypatch.setenv("OWNED_SOURCE_TOKEN", "test-only-secret")
    db = _db(_source())

    @contextmanager
    def factory():
        yield db

    async def reader(_source, _path, _credential):
        raise AssertionError("reader must not run")

    registry = ToolHandlerRegistry()
    register_read_source(
        registry, db_factory=factory, scope=_scope(), tool_name="business.read",
        version="v1", reader=reader,
    )
    outcome = asyncio.run(ToolExecutor(registry=registry).execute(
        ToolCall(tool_name="business.read", arguments={
            "operation_id": "account.read", "entity_id": "AC-104"
        }),
        scope=_scope(), acl=ToolACL(
            allowed_tools=("business.read",), network_egress_allowed=True
        ),
    ))
    assert outcome.status is ToolOutcomeStatus.EGRESS_REFUSED
    assert outcome.result is None



def public_ecb_source(kind="ecb_daily_xml",**changes):
    value=_source(credential_env=None,public_reference=kind,
                  origin="https://www.ecb.europa.eu" if kind=="ecb_daily_xml" else "https://data-api.ecb.europa.eu",
                  operations={"finance.ecb-latest":{"path_template":"/stats/eurofxref/eurofxref-daily.xml" if kind=="ecb_daily_xml" else "/service/data/EXR/D.USD.EUR.SP00.A"}})
    value.update(changes);return value


def test_public_ecb_keeps_caller_scope_and_no_forged_credential(monkeypatch):
    monkeypatch.delenv("OWNED_SOURCE_TOKEN",raising=False)
    db=_db(public_ecb_source())
    source=get_read_source_in_session(db,scope=_scope(),tool_name="business.read",version="v1")
    assert source.public_reference=="ecb_daily_xml" and source.credential_env is None
    for scope in (_scope(tenant="other"),_scope(workspace="other"),_scope(capabilities=frozenset())):
        with pytest.raises(ReadSourceRefused):get_read_source_in_session(db,scope=scope,tool_name="business.read",version="v1")
    with pytest.raises(ReadSourceRefused):get_read_source_in_session(_db(_source()),scope=_scope(),tool_name="business.read",version="v1")


@pytest.mark.parametrize("change",[{"credential_env":"SECRET"},{"origin":"https://evil.example"},{"public_reference":"generic_public"},{"operations":{"finance.ecb-latest":{"path_template":"/admin"}}},{"operations":{"account.read":{"path_template":"/stats/eurofxref/eurofxref-daily.xml"}}}])
def test_public_reference_is_not_a_generic_anonymous_network_escape(change):
    with pytest.raises(ValidationError):ReadSourceBinding.model_validate(public_ecb_source(**change))
