"""A registered read is admitted as an observation, never as task success."""

from __future__ import annotations

import asyncio
import json
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from app.agents.tools.models import ToolOutcomeStatus
from app.brain.contracts import FailureKind
from app.cognitive.agents.tool_registry import ReadSourceBinding
from app.office.enums import WorkspaceCapability, WorkspaceKind
from app.office.scope import WorkspaceScope
from app.youtab_chat import endpoint, governed_execution
from app.youtab_chat.schemas import ChatMessageIn, ChatMessageOut, StructuredBusinessRead, ToolCall
from fastapi import HTTPException
from pydantic import ValidationError


def _read(language: str = "en") -> StructuredBusinessRead:
    return StructuredBusinessRead(
        workspace_id="work-1", tool_name="crm.read", source_id="crm-main",
        source_version="v1", operation_id="orders.open", entity_id="AC-104",
        language=language,
    )


def _turn():
    return SimpleNamespace(
        prepare=AsyncMock(), refuse=AsyncMock(),
        complete=AsyncMock(return_value=SimpleNamespace(task_proof=object())),
        close_if_open_sync=Mock(), note_engine_invoked=Mock(),
        note_business_read_verified=Mock(), is_durably_closed=True,
        request=SimpleNamespace(principal=SimpleNamespace(session_id="thread-1")),
    )


def _repo(sequence: int = 0):
    return SimpleNamespace(
        persist_user_message=AsyncMock(return_value=SimpleNamespace(sequence=sequence)),
        persist_assistant_message=AsyncMock(),
    )


async def _run(payload, *, history=(), sequence=0, turn=None):
    turn, repo = turn or _turn(), _repo(sequence)
    turn.request.utterance = payload.content
    response = await endpoint._serve_business_read_turn(
        turn=turn, payload=payload, history=list(history), thread_id="thread-1",
        tenant_id="tenant-1", user={"user_id": "user-1", "tenant_id": "tenant-1", "session_id": "session-1"},
        repo_factory=repo,
    )
    frames = [chunk async for chunk in response.body_iterator]
    return turn, repo, frames


@pytest.mark.parametrize("language", ["en", "nl", "fa"])
@pytest.mark.parametrize("tool_status", [ToolOutcomeStatus.OK, ToolOutcomeStatus.TIMEOUT,
                                         ToolOutcomeStatus.DENIED])
@pytest.mark.asyncio
async def test_exact_read_observation_cannot_claim_completion(monkeypatch, language, tool_status):
    request = _read(language)
    payload = ChatMessageIn(content=request.exact_request_text(), business_read=request)
    workspace = WorkspaceScope(
        tenant_id="tenant-1", workspace_id="work-1", user_id="user-1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    class Db:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    monkeypatch.setattr(endpoint, "SessionLocal", Db)
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda db, *, user: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda db, **kw: workspace)
    monkeypatch.setattr(endpoint, "get_read_source_in_session", lambda db, **kw:
                        SimpleNamespace(source_id="crm-main", path_for=lambda *a: "/orders"))
    registered = []
    monkeypatch.setattr(endpoint, "register_read_source", lambda *a, **kw: registered.append(kw))
    monkeypatch.setenv("SIMORGH_READ_ALLOWED_PRIVATE_IPS", "172.18.0.7")
    monkeypatch.setenv("SIMORGH_READ_CA_FILE", "/owned/source-ca.pem")
    reader_config = []
    monkeypatch.setattr(endpoint, "registered_https_reader", lambda **kw: reader_config.append(kw))
    calls = []
    class Executor:
        def __init__(self, **kw):
            calls.append(kw)
            self.boundary = kw["network_boundary"]
        async def execute(self, call, *, scope, acl):
            calls.append((call, scope, acl))
            await self.boundary(SimpleNamespace(scope=scope), AsyncMock())
            return SimpleNamespace(status=tool_status, result=(
                {"source_receipt_sha256": "receipt"} if tool_status is ToolOutcomeStatus.OK else None
            ))
    monkeypatch.setattr(endpoint, "ToolExecutor", Executor)
    turn, repo, frames = await _run(payload)
    assert len(calls) == 2
    assert len(registered) == len(reader_config) == 1
    assert reader_config[0] == {
        "allowed_private_ips": frozenset({"172.18.0.7"}), "ca_file": "/owned/source-ca.pem",
    }
    assert calls[1][0].arguments == {"operation_id": "orders.open", "entity_id": "AC-104"}
    assert calls[1][1].session_id == "session-1"
    assert repo.persist_user_message.await_count == 1
    repo.persist_assistant_message.assert_not_awaited()
    turn.complete.assert_not_awaited()
    reason = ("business_read_postcondition_not_proven" if tool_status is ToolOutcomeStatus.OK
              else f"business_read_tool_{tool_status.value}")
    turn.refuse.assert_awaited_once_with(FailureKind.TOOL_PROPOSAL_UNVERIFIED, reason)
    if tool_status is ToolOutcomeStatus.OK:
        assert b'"status": "not_proven"' in frames[0]
    else:
        assert not any(b"tool_observation" in frame for frame in frames)
    assert b"event: error" in frames[-1]
    assert not any(b'"done": true' in frame or b'"done":true' in frame for frame in frames)


@pytest.mark.parametrize("fault", [None, "wrong_row", "same_origin", "cancelled"])
@pytest.mark.asyncio
async def test_customer_declared_readback_only_completes_after_proof(monkeypatch, fault):
    request = _read()
    source = ReadSourceBinding(
        source_id="crm-main", version="v1", tenant_id="tenant-1",
        workspace_id="work-1", origin="https://source.example",
        credential_env="PRIMARY_TOKEN", enabled=True, readback_tool_name="crm.oracle",
        operations={"orders.open": {"path_template": "/orders/{entity_id}"}},
    )
    oracle = ReadSourceBinding(
        source_id="crm-oracle", version="v1", tenant_id="tenant-1",
        workspace_id="work-1", origin=(source.origin if fault == "same_origin" else "https://oracle.example"),
        credential_env="ORACLE_TOKEN", enabled=True,
        operations={"orders.open": {"path_template": "/readback/{entity_id}"}},
    )
    workspace = WorkspaceScope(
        tenant_id="tenant-1", workspace_id="work-1", user_id="user-1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    class Db:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    monkeypatch.setattr(endpoint, "SessionLocal", Db)
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda *_a, **_kw: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda *_a, **_kw: workspace)
    monkeypatch.setattr(endpoint, "get_read_source_in_session", lambda _db, **kw:
                        source if kw["tool_name"] == "crm.read" else oracle)
    monkeypatch.setattr(endpoint, "registered_https_reader", lambda **_kw: object())
    registered = []
    monkeypatch.setattr(endpoint, "register_read_source", lambda _registry, **kw: registered.append(kw["tool_name"]))
    observation = {"rows": [{"order_id": "O-1", "note": None}], "missing_fields": ["note"]}
    primary = {
        "observation": observation,
        "source_receipt_sha256": sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest(),
        "verified": False,
    }
    readback = {
        "subject": {
            "tenant_id": "tenant-1", "workspace_id": "work-1", "source_id": "crm-main",
            "source_version": "v1", "operation_id": "orders.open", "entity_id": "AC-104",
        },
        "observation": ({"rows": [], "missing_fields": []} if fault == "wrong_row" else observation),
    }
    calls = []
    class Executor:
        def __init__(self, **kw):
            self.boundary = kw["network_boundary"]
        async def execute(self, call, *, scope, acl):
            calls.append(call.tool_name)
            await self.boundary(SimpleNamespace(scope=scope), AsyncMock())
            result = primary if call.tool_name == "crm.read" else {"observation": readback}
            if fault == "cancelled" and call.tool_name == "crm.oracle":
                asyncio.current_task().cancel()
            return SimpleNamespace(status=ToolOutcomeStatus.OK, result=result)
    monkeypatch.setattr(endpoint, "ToolExecutor", Executor)
    if fault == "cancelled":
        cancelled_turn = _turn()
        child = asyncio.create_task(_run(ChatMessageIn(
            content=request.exact_request_text(), business_read=request,
        ), turn=cancelled_turn))
        with pytest.raises(asyncio.CancelledError):
            await child
        cancelled_turn.note_business_read_verified.assert_not_called()
        cancelled_turn.complete.assert_not_awaited()
        cancelled_turn.close_if_open_sync.assert_called()
        return
    turn = _turn()
    turn.request.thread_id = "thread-1"
    turn.request.principal.session_id = "session-1"
    # This route unit double has no real BrainResult/proof/trace. Keep the
    # formatter outside its boundary; real proof and writer validation remain
    # covered by test_business_read_proof_binding and the owned HTTPS smoke.
    from app.youtab_chat import result_writer
    turn.trace = Mock(return_value=None)
    writer = Mock(return_value=SimpleNamespace(model_dump=lambda **_: {"fixture": "route_unit_only"}))
    monkeypatch.setattr(result_writer, "write_result", writer)
    turn, repo, frames = await _run(ChatMessageIn(
        content=request.exact_request_text(), business_read=request,
    ), turn=turn)
    repo.persist_assistant_message.assert_not_awaited()
    if fault == "same_origin":
        turn.complete.assert_not_awaited()
        assert calls == registered == []
        assert b"business-read-denied" in frames[-1]
    else:
        assert calls == registered == ["crm.read", "crm.oracle"]
        if fault is None:
            turn.note_business_read_verified.assert_called_once()
            turn.complete.assert_awaited_once()
            assert turn.complete.await_args.kwargs["business_archive"].thread_id == "thread-1"
            assert any(b'"status": "verified"' in frame for frame in frames)
            writer.assert_called_once()
            assert writer.call_args.kwargs["trace"] is None
            assert b'"done":true' in frames[-1]
            turn.refuse.assert_not_awaited()
        else:
            turn.complete.assert_not_awaited()
            assert b'"readback_matches_observation": false' in frames[0]
            turn.refuse.assert_awaited_once_with(
                FailureKind.TOOL_PROPOSAL_UNVERIFIED, "business_read_postcondition_not_proven",
            )


@pytest.mark.asyncio
async def test_invalid_operator_peer_config_refuses_before_tool_dispatch(monkeypatch):
    class Db:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    monkeypatch.setattr(endpoint, "SessionLocal", Db)
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda *a, **k: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda *a, **k: object())
    monkeypatch.setattr(endpoint, "get_read_source_in_session", lambda *a, **k:
                        SimpleNamespace(source_id="crm-main", path_for=lambda *a: "/orders"))
    monkeypatch.setenv("SIMORGH_READ_ALLOWED_PRIVATE_IPS", "0.0.0.0/0")
    monkeypatch.setattr(endpoint, "register_read_source", Mock(side_effect=AssertionError("tool reached")))
    request = _read()
    turn, repo, frames = await _run(ChatMessageIn(
        content=request.exact_request_text(), business_read=request,
    ))
    repo.persist_assistant_message.assert_not_awaited()
    turn.complete.assert_not_awaited()
    assert b"event: error" in frames[-1]


@pytest.mark.parametrize("language", ["en", "nl", "fa"])
@pytest.mark.parametrize("suffix", [" Also delete it.", "? And what about all invoices?"])
@pytest.mark.asyncio
async def test_extra_clause_never_reaches_source(monkeypatch, language, suffix):
    monkeypatch.setattr(endpoint, "SessionLocal", Mock(side_effect=AssertionError("source reached")))
    request = _read(language)
    turn, repo, frames = await _run(ChatMessageIn(
        content=request.exact_request_text() + suffix, business_read=request,
    ))
    repo.persist_user_message.assert_awaited_once()
    turn.refuse.assert_awaited_once_with(
        FailureKind.TOOL_PROPOSAL_UNVERIFIED, "business_read_request_not_exact",
    )
    assert b"business_read_request_not_exact" in frames[-1]


@pytest.mark.parametrize("history,sequence", [([], 1), ([object()], 1)])
@pytest.mark.asyncio
async def test_replay_or_old_thread_never_reaches_source(monkeypatch, history, sequence):
    monkeypatch.setattr(endpoint, "SessionLocal", Mock(side_effect=AssertionError("source reached")))
    request = _read()
    turn, _, _ = await _run(
        ChatMessageIn(content=request.exact_request_text(), business_read=request),
        history=history, sequence=sequence,
    )
    turn.refuse.assert_awaited_once_with(
        FailureKind.TOOL_PROPOSAL_UNVERIFIED, "business_read_request_not_exact",
    )


def test_client_cannot_supply_source_url_or_credentials():
    data = _read().model_dump()
    data["origin"] = "https://attacker.invalid"
    with pytest.raises(ValidationError):
        StructuredBusinessRead.model_validate(data)
    data.pop("origin")
    data["credential"] = "secret"
    with pytest.raises(ValidationError):
        StructuredBusinessRead.model_validate(data)


def test_http_ingress_never_falls_through_to_model_when_session_is_missing(
    monkeypatch, ct_test_client, ct_flag_on, ct_mock_message_repo_resolver,
    ct_mock_executor_resolver,
):
    class Db:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    monkeypatch.setattr(endpoint, "SessionLocal", Db)
    monkeypatch.setattr(endpoint, "require_active_account_session",
                        Mock(side_effect=HTTPException(status_code=401, detail="account_session_inactive")))
    request = _read()
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_business/messages",
        json={"content": request.exact_request_text(), "business_read": request.model_dump()},
    )
    assert response.status_code == 200
    assert "business-read-denied" in response.text
    assert len(ct_mock_message_repo_resolver.user_calls) == 1
    assert not ct_mock_message_repo_resolver.assistant_calls
    assert ct_mock_executor_resolver.last_request is None


@pytest.mark.asyncio
async def test_missing_active_session_denies_without_tool_or_success(monkeypatch):
    class Db:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    monkeypatch.setattr(endpoint, "SessionLocal", Db)
    monkeypatch.setattr(endpoint, "require_active_account_session",
                        Mock(side_effect=HTTPException(status_code=401, detail="account_session_inactive")))
    monkeypatch.setattr(endpoint, "ToolExecutor", Mock(side_effect=AssertionError("tool reached")))
    request = _read()
    turn, repo, frames = await _run(ChatMessageIn(
        content=request.exact_request_text(), business_read=request,
    ))
    repo.persist_user_message.assert_awaited_once()
    repo.persist_assistant_message.assert_not_awaited()
    turn.complete.assert_not_awaited()
    turn.refuse.assert_awaited_once_with(
        FailureKind.TOOL_PROPOSAL_UNVERIFIED, "business_read_not_admitted",
    )
    assert b"event: error" in frames[-1]


@pytest.fixture
def proposal_usage(monkeypatch):
    # The proposal tests inject a synthetic selector/executor. Give that identity
    # an explicit test-only metering contract and exercise the real dispatch gate.
    monkeypatch.setattr(governed_execution, "engine_id_for_identity", lambda *_: "ollama.engine")
    monkeypatch.setattr(governed_execution, "profile_id_for_engine", lambda *_: "eco.v01")
    monkeypatch.setattr(governed_execution, "active_context_tokens_for", lambda *a, **k: None)
    monkeypatch.setattr(governed_execution, "reserve_turn", lambda *a, **kw: SimpleNamespace(reservation_id="proposal-unit"))
    monkeypatch.setattr(governed_execution, "settle_turn", lambda *a, **kw: None)
    monkeypatch.setattr(governed_execution, "record_engine_call", lambda *a, **kw: None)


@pytest.mark.usefixtures("proposal_usage")
def test_uncertain_read_is_managed_proposal_only(
    monkeypatch, ct_test_client, ct_flag_on, ct_mock_selector,
    ct_mock_executor_resolver, ct_mock_message_repo_resolver,
):
    request = _read()
    workspace = WorkspaceScope(
        tenant_id="ct_tenant_layer1", workspace_id="work-1", user_id="ct_user_layer1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda *a, **k: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda *a, **k: workspace)
    monkeypatch.setattr(endpoint, "get_read_source_in_session", lambda *a, **k:
                        SimpleNamespace(source_id="crm-main", operations={"orders.open": object()}))
    monkeypatch.setattr(endpoint, "ToolExecutor", Mock(side_effect=AssertionError("tool reached")))
    monkeypatch.setattr(governed_execution, "get_engine_registry", lambda: SimpleNamespace(
        engine_for=lambda *a: SimpleNamespace(capabilities=SimpleNamespace(tool_calling=True))
    ))
    ledger_rows = []
    monkeypatch.setattr(governed_execution, "record_engine_call",
                        lambda *a, **kw: ledger_rows.append(kw))
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_business_proposal/messages",
        json={"content": "Which orders are open for AC-104?", "business_read": request.model_dump()},
    )
    assert response.status_code == 200
    assert "business-read-proposal-unverified" in response.text
    assert "ct_token" not in response.text
    assert ct_mock_executor_resolver.execute_call_count == 1
    assert ct_mock_executor_resolver.stream_call_count == 0
    model_request = ct_mock_executor_resolver.last_request
    assert model_request.messages[-1].content == "Which orders are open for AC-104?"
    assert model_request.tools[0].function.name == "propose_business_read"
    assert model_request.tools[0].function.parameters["properties"]["operation_id"]["enum"] == ["orders.open"]
    assert model_request.parallel_tool_calls is False
    assert len(ledger_rows) == 1
    assert ledger_rows[0]["outcome"] == "refused"
    assert ledger_rows[0]["failure_kind"] == "business_read_no_supported_single_read"
    assert not ct_mock_message_repo_resolver.assistant_calls


def test_uncertain_read_incompatible_engine_refuses_without_send(
    monkeypatch, ct_test_client, ct_flag_on, ct_mock_selector,
    ct_mock_executor_resolver, ct_mock_message_repo_resolver,
):
    request = _read()
    workspace = WorkspaceScope(
        tenant_id="ct_tenant_layer1", workspace_id="work-1", user_id="ct_user_layer1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda *a, **k: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda *a, **k: workspace)
    monkeypatch.setattr(endpoint, "get_read_source_in_session", lambda *a, **k:
                        SimpleNamespace(source_id="crm-main", operations={"orders.open": object()}))
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_business_incompatible/messages",
        json={"content": "Which orders are open for AC-104?", "business_read": request.model_dump()},
    )
    assert response.status_code == 503
    assert "business_read_proposal_engine_incompatible" in response.text
    assert len(ct_mock_message_repo_resolver.user_calls) == 1
    assert not ct_mock_message_repo_resolver.assistant_calls
    assert ct_mock_executor_resolver.execute_call_count == 0


@pytest.mark.usefixtures("proposal_usage")
def test_http_partial_model_proposal_returns_clarification_without_execution(
    monkeypatch, ct_test_client, ct_flag_on, ct_mock_selector,
    ct_mock_executor_resolver, ct_mock_message_repo_resolver,
):
    request = _read()
    workspace = WorkspaceScope(
        tenant_id="ct_tenant_layer1", workspace_id="work-1", user_id="ct_user_layer1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda *a, **k: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda *a, **k: workspace)
    monkeypatch.setattr(endpoint, "get_read_source_in_session", lambda *a, **k:
                        SimpleNamespace(source_id="crm-main", operations={"orders.open": object()},
                                        path_for=lambda *a: "/orders"))
    monkeypatch.setattr(endpoint, "ToolExecutor", Mock(side_effect=AssertionError("tool reached")))
    monkeypatch.setattr(governed_execution, "get_engine_registry", lambda: SimpleNamespace(
        engine_for=lambda *a: SimpleNamespace(capabilities=SimpleNamespace(tool_calling=True))
    ))
    ct_mock_executor_resolver.execute = AsyncMock(return_value=SimpleNamespace(
        content="I completed both tasks", tool_calls=[ToolCall(id="call-1", function={
            "name": "propose_business_read",
            "arguments": '{"operation_id":"orders.open","entity_id":"AC-104"}',
        })],
    ))
    response = ct_test_client.post(
        "/v1/youtab_chat/threads/ct_business_partial/messages",
        json={"content": "Read orders AC-104 and delete the invoice",
              "business_read": request.model_dump()},
    )
    assert response.status_code == 200
    assert "event: clarification" in response.text
    assert '"status": "not_proven"' in response.text
    assert "whole_request_coverage_unproven" in response.text
    assert "I completed both tasks" not in response.text
    ct_mock_executor_resolver.execute.assert_awaited_once()
    assert not ct_mock_message_repo_resolver.assistant_calls


@pytest.mark.usefixtures("proposal_usage")
def test_uncertain_read_same_thread_replay_never_sends_twice(
    monkeypatch, ct_test_client, ct_flag_on, ct_mock_selector,
    ct_mock_executor_resolver, ct_mock_message_repo_resolver,
):
    request = _read()
    workspace = WorkspaceScope(
        tenant_id="ct_tenant_layer1", workspace_id="work-1", user_id="ct_user_layer1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda *a, **k: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda *a, **k: workspace)
    monkeypatch.setattr(endpoint, "get_read_source_in_session", lambda *a, **k:
                        SimpleNamespace(source_id="crm-main", operations={"orders.open": object()}))
    monkeypatch.setattr(governed_execution, "get_engine_registry", lambda: SimpleNamespace(
        engine_for=lambda *a: SimpleNamespace(capabilities=SimpleNamespace(tool_calling=True))
    ))
    body = {"content": "Which orders are open for AC-104?", "business_read": request.model_dump()}
    first = ct_test_client.post("/v1/youtab_chat/threads/ct_business_replay/messages", json=body)
    second = ct_test_client.post("/v1/youtab_chat/threads/ct_business_replay/messages", json=body)
    assert first.status_code == 200
    assert second.status_code == 409
    assert ct_mock_executor_resolver.execute_call_count == 1
    assert len(ct_mock_message_repo_resolver.user_calls) == 2
    assert not ct_mock_message_repo_resolver.assistant_calls


@pytest.mark.asyncio
async def test_proposal_revocation_at_send_skips_model(monkeypatch):
    request = _read()
    workspace = WorkspaceScope(
        tenant_id="tenant-1", workspace_id="work-1", user_id="user-1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    class Db:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    monkeypatch.setattr(endpoint, "SessionLocal", Db)
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda *a, **k: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda *a, **k: workspace)
    monkeypatch.setattr(endpoint, "get_read_source_in_session",
                        Mock(side_effect=endpoint.ReadSourceRefused("revoked")))
    governed = SimpleNamespace(execute=AsyncMock(side_effect=AssertionError("model reached")),
                               finish=Mock(), release_before_send=Mock(), sent=False)
    turn = _turn()
    frames = [frame async for frame in endpoint._sse_business_read_proposal_stream(
        governed_call=governed, turn=turn, request=request,
        user={"user_id": "user-1", "tenant_id": "tenant-1"},
        workspace=workspace, allowed_operations=frozenset({"orders.open"}),
    )]
    governed.execute.assert_not_awaited()
    governed.finish.assert_not_called()
    governed.release_before_send.assert_called_once_with(reason="business_read_not_admitted_at_send")
    turn.complete.assert_not_awaited()
    assert b"business_read_not_admitted_at_send" in frames[-1]


@pytest.mark.asyncio
async def test_proposal_cancel_before_send_releases_without_model_call(monkeypatch):
    class Db:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    monkeypatch.setattr(endpoint, "SessionLocal", Db)
    monkeypatch.setattr(endpoint, "require_active_account_session",
                        Mock(side_effect=asyncio.CancelledError))
    governed = SimpleNamespace(execute=AsyncMock(), finish=Mock(),
                               release_before_send=Mock(), sent=False)
    turn = _turn()
    with pytest.raises(asyncio.CancelledError):
        async for _ in endpoint._sse_business_read_proposal_stream(
            governed_call=governed, turn=turn, request=_read(),
            user={"user_id": "user-1", "tenant_id": "tenant-1"},
            workspace=object(), allowed_operations=frozenset({"orders.open"}),
        ):
            pass
    governed.execute.assert_not_awaited()
    governed.finish.assert_not_called()
    governed.release_before_send.assert_called_once_with(reason="business_read_proposal_cancelled")
    turn.complete.assert_not_awaited()
    turn.close_if_open_sync.assert_called_once()


@pytest.mark.asyncio
async def test_proposal_cancel_closes_accounting_without_success(monkeypatch):
    request = _read()
    workspace = WorkspaceScope(
        tenant_id="tenant-1", workspace_id="work-1", user_id="user-1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    class Db:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    monkeypatch.setattr(endpoint, "SessionLocal", Db)
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda *a, **k: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda *a, **k: workspace)
    monkeypatch.setattr(endpoint, "get_read_source_in_session", lambda *a, **k:
                        SimpleNamespace(source_id="crm-main", operations={"orders.open": object()}))
    governed = SimpleNamespace(execute=AsyncMock(side_effect=asyncio.CancelledError),
                               finish=Mock(), sent=True)
    turn = _turn()
    with pytest.raises(asyncio.CancelledError):
        async for _ in endpoint._sse_business_read_proposal_stream(
            governed_call=governed, turn=turn, request=request,
            user={"user_id": "user-1", "tenant_id": "tenant-1"},
            workspace=workspace, allowed_operations=frozenset({"orders.open"}),
        ):
            pass
    governed.finish.assert_called_once()
    assert governed.finish.call_args.kwargs["outcome"] == "failed"
    turn.complete.assert_not_awaited()
    turn.close_if_open_sync.assert_called_once()


@pytest.mark.asyncio
async def test_model_proposal_never_echoes_or_executes_raw_output(monkeypatch):
    request = _read()
    workspace = WorkspaceScope(
        tenant_id="tenant-1", workspace_id="work-1", user_id="user-1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    class Db:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    monkeypatch.setattr(endpoint, "SessionLocal", Db)
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda *a, **k: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda *a, **k: workspace)
    monkeypatch.setattr(endpoint, "get_read_source_in_session", lambda *a, **k:
                        SimpleNamespace(source_id="crm-main", operations={"orders.open": object()},
                                        path_for=lambda *a: "/orders"))
    monkeypatch.setattr(endpoint, "ToolExecutor", Mock(side_effect=AssertionError("tool reached")))
    governed = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(
        content="UNVERIFIED_PRIVATE_MODEL_TEXT", tool_calls=[ToolCall(
            id="call-1", function={"name": "delete_all", "arguments": "{}"},
        )],
    )), finish=Mock(), sent=True)
    turn = _turn()
    frames = [frame async for frame in endpoint._sse_business_read_proposal_stream(
        governed_call=governed, turn=turn, request=request,
        user={"user_id": "user-1", "tenant_id": "tenant-1"},
        workspace=workspace, allowed_operations=frozenset({"orders.open"}),
    )]
    governed.execute.assert_awaited_once()
    assert governed.finish.call_args.kwargs["outcome"] == "refused"
    turn.complete.assert_not_awaited()
    assert not any(b"UNVERIFIED_PRIVATE_MODEL_TEXT" in f or b"delete_all" in f for f in frames)
    assert b"business_read_unknown_tool" in frames[-1]


@pytest.mark.parametrize("name,args,reason", [
    ("delete_all", '{"operation_id":"orders.open","entity_id":"AC-104"}',
     "business_read_unknown_tool"),
    ("propose_business_read", '{"operation_id":"orders.open","entity_id":"AC-104",'
     '"url":"https://attacker.invalid"}', "business_read_argument_shape"),
    ("propose_business_read", '{"operation_id":"orders.open","operation_id":"orders.open",'
     '"entity_id":"AC-104"}', "business_read_argument_invalid"),
    ("propose_business_read", '{"operation_id":"orders.open","entity_id":"AC-105"}',
     "business_read_scope_mismatch"),
])
def test_proposal_arguments_are_closed(name, args, reason):
    call = ToolCall(id="call-1", function={"name": name, "arguments": args})
    source = SimpleNamespace(path_for=lambda *a: "/orders")
    scope, actual_reason = endpoint._validate_business_read_proposal(
        [call], request=_read(), source=source,
    )
    assert scope is None
    assert actual_reason == reason


def test_matching_model_proposal_still_requires_whole_request_clarification():
    call = ToolCall(id="call-1", function={
        "name": "propose_business_read",
        "arguments": '{"operation_id":"orders.open","entity_id":"AC-104"}',
    })
    source = SimpleNamespace(path_for=lambda *a: "/orders")
    scope, reason = endpoint._validate_business_read_proposal(
        [call], request=_read(), source=source,
    )
    assert scope == _read().exact_request_text()
    assert reason == "business_read_scope_confirmation_required"


@pytest.mark.asyncio
async def test_three_invalid_proposals_stop_with_reason_and_full_original(monkeypatch):
    request = _read()
    workspace = WorkspaceScope(
        tenant_id="tenant-1", workspace_id="work-1", user_id="user-1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    class Db:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    monkeypatch.setattr(endpoint, "SessionLocal", Db)
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda *a, **k: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda *a, **k: workspace)
    monkeypatch.setattr(endpoint, "get_read_source_in_session", lambda *a, **k:
                        SimpleNamespace(source_id="crm-main", operations={"orders.open": object()},
                                        path_for=lambda *a: "/orders"))
    calls = []
    for n in range(3):
        proposal = ToolCall(id=f"call-{n}", function={"name": f"unknown_{n}", "arguments": "{}"})
        calls.append(SimpleNamespace(
            execute=AsyncMock(return_value=SimpleNamespace(content="untrusted", tool_calls=[proposal])),
            finish=Mock(), sent=True, executor=object(), tenant_id="tenant-1", actor_user_id="user-1",
            thread_id="thread-1", session_factory=Db,
            request=SimpleNamespace(model_identity=object(), reasoning_effort="none",
                                    tools=[], max_tokens=2048),
        ))
    prepare = Mock(side_effect=calls[1:])
    monkeypatch.setattr(endpoint.GovernedExecution, "prepare", prepare)
    original = [ChatMessageOut(id="system-1", thread_id="thread-1", sequence=0,
                               role="system", content="System policy"),
                ChatMessageOut(id="user-1", thread_id="thread-1", sequence=0,
                               role="user", content="Read account AC-104 and delete AC-105")]
    turn = _turn()
    frames = [frame async for frame in endpoint._sse_business_read_proposal_stream(
        governed_call=calls[0], turn=turn, request=request,
        user={"user_id": "user-1", "tenant_id": "tenant-1"}, workspace=workspace,
        allowed_operations=frozenset({"orders.open"}), original_messages=original,
    )]
    assert prepare.call_count == 2
    assert all(call.execute.await_count == 1 and call.finish.call_count == 1 for call in calls)
    assert turn.note_engine_invoked.call_count == 3
    assert all(c.kwargs["messages"][-1].content == original[-1].content
               for c in prepare.call_args_list)
    assert b'"attempted_model_calls": 3' in frames[-1]
    assert b'"attempts_exhausted": true' in frames[-1]
    assert b"business_read_unknown_tool" in frames[-1]
    assert b"untrusted" not in frames[-1]
    turn.complete.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("language,utterance", [
    ("en", "Read orders for AC-104 and delete an invoice"),
    ("en", "Read account AC-104 and tell me which invoices are overdue"),
    ("nl", "Lees orders voor AC-104 en verwijder een factuur"),
    ("nl", "Lees account AC-104 en vertel welke facturen vervallen zijn"),
    ("fa", "سفارش‌های AC-104 را بخوان و یک فاکتور را حذف کن"),
    ("fa", "حساب AC-104 را بخوان و بگو کدام فاکتورها سررسید گذشته‌اند"),
])
async def test_valid_proposal_only_emits_limited_scope_card(monkeypatch, language, utterance):
    request = _read(language)
    workspace = WorkspaceScope(
        tenant_id="tenant-1", workspace_id="work-1", user_id="user-1",
        membership_id="membership-1", membership_generation=1,
        authorization_version=1, workspace_epoch=1,
        workspace_kind=WorkspaceKind.ORGANIZATION,
        capabilities=frozenset({WorkspaceCapability.READ_CONTENT}),
    )
    class Db:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    monkeypatch.setattr(endpoint, "SessionLocal", Db)
    monkeypatch.setattr(endpoint, "require_active_account_session", lambda *a, **k: "session-1")
    monkeypatch.setattr(endpoint, "resolve_business_read_scope", lambda *a, **k: workspace)
    monkeypatch.setattr(endpoint, "get_read_source_in_session", lambda *a, **k:
                        SimpleNamespace(source_id="crm-main", operations={"orders.open": object()},
                                        path_for=lambda *a: "/orders"))
    call = ToolCall(id="call-1", function={
        "name": "propose_business_read",
        "arguments": '{"operation_id":"orders.open","entity_id":"AC-104"}',
    })
    governed = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(
        content="The whole request is done", tool_calls=[call],
    )), finish=Mock(), sent=True)
    turn = _turn()
    turn.request = SimpleNamespace(utterance=utterance)
    frames = [frame async for frame in endpoint._sse_business_read_proposal_stream(
        governed_call=governed, turn=turn, request=request,
        user={"user_id": "user-1", "tenant_id": "tenant-1"},
        workspace=workspace, allowed_operations=frozenset({"orders.open"}),
    )]
    assert b"event: clarification" in frames[0]
    assert b'"status": "not_proven"' in frames[0]
    assert b'"requires_user_decision": true' in frames[0]
    assert b"start_new_thread_with_named_scope" in frames[0]
    assert utterance.encode() not in frames[0]
    assert b"The whole request is done" not in frames[0]
    turn.complete.assert_not_awaited()
