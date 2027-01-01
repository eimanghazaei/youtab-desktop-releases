"""Bounded HTTP regression of the Runtime compatibility bridge.

The provider, registry, and accounting store are local test doubles. Request
validation, route dispatch, wire translation, and the governed call lifecycle
remain real.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from app.auth.tokens import create_access_token
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.inference import routes, service
from app.inference.schemas import ChatCompletionsRequest
from app.youtab_chat import governed_execution as governed
from app.youtab_chat.executors.protocol import (
    ExecutionResult,
    TokenFrame,
    ToolCallDelta,
    ToolCallFunctionDelta,
)
from app.youtab_chat.schemas import ToolCall
from fastapi import FastAPI
from fastapi.testclient import TestClient

MODEL = "openai.test_engine"
BASE = {"model": MODEL, "messages": [{"role": "user", "content": "hello"}]}
TOOL = {
    "type": "function",
    "function": {"name": "lookup", "parameters": {"type": "object"}},
}


class FakeExecutor:
    performs_inference = True

    def __init__(self, *, text: str = "", tool: bool = False) -> None:
        self.text = text
        self.tool = tool
        self.requests = []

    async def execute(self, request):
        self.requests.append(request)
        request.usage.record_provider_usage(
            {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        )
        proposals = (
            [ToolCall(id="call-1", function={"name": "lookup", "arguments": '{"id":1}'})]
            if self.tool
            else []
        )
        return ExecutionResult(
            content=self.text,
            tool_calls=proposals,
            model_identity=request.model_identity,
            finish_reason="tool_calls" if proposals else "stop",
        )

    async def stream(self, request):
        self.requests.append(request)
        yield TokenFrame(delta="Hello ")
        yield TokenFrame(
            delta="world",
            tool_call_deltas=[
                ToolCallDelta(
                    index=0,
                    id="call-1",
                    type="function",
                    function=ToolCallFunctionDelta(name="lookup", arguments='{"id":1}'),
                )
            ],
        )
        request.usage.record_provider_usage(
            {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        )
        yield TokenFrame(done=True, finish_reason="tool_calls")


@pytest.fixture
def bridge(monkeypatch):
    events = []
    executor = FakeExecutor()
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_simorgh_principal] = lambda: {
        "tenant_id": "tenant-from-token",
        "user_id": "user-from-token",
        "organization_id": None,
        "workspace_id": "workspace-from-token",
        "session_id": "session-from-token",
    }
    engine = SimpleNamespace(
        engine_id=MODEL,
        provider_id="openai",
        family="openai",
        variant="test-engine",
        capabilities=SimpleNamespace(tool_calling=True, semantic_streaming=True, structured_output=True, modalities=("text", "image")),
    )
    monkeypatch.setattr(routes, "resolve_assignable_engine", lambda *a, **k: engine)
    monkeypatch.setattr(routes, "lookup", lambda _: executor)
    monkeypatch.setattr(service, "inference_binding_for_engine", lambda _: (MODEL, "eco.v01"))
    monkeypatch.setattr(
        governed, "get_engine_registry", lambda: SimpleNamespace(engine_for=lambda *a: engine)
    )
    monkeypatch.setattr(governed, "engine_id_for_identity", lambda *a: MODEL)
    monkeypatch.setattr(governed, "profile_id_for_engine", lambda _: "eco.v01")
    monkeypatch.setattr(governed, "active_context_tokens_for", lambda *a, **k: None)
    monkeypatch.setattr(governed, "identity_is_local_runtime", lambda _: False)
    monkeypatch.setattr(
        governed,
        "reserve_turn",
        lambda *a, **k: (
            events.append(("reserve", k["billing_account_id"], k["principal_user_id"])),
            SimpleNamespace(reservation_id="reservation-1"),
        )[1],
    )
    monkeypatch.setattr(
        governed,
        "record_engine_call",
        lambda *a, **k: events.append(("ledger", k["outcome"], k["tokens_reported"])),
    )
    monkeypatch.setattr(
        governed,
        "settle_turn",
        lambda *a, **k: events.append(("settle", k["reservation_id"])),
    )
    monkeypatch.setattr(governed, "record_llm_turn", lambda **k: None)
    return TestClient(app), executor, events


@pytest.mark.parametrize(
    "text,propose,expected_content",
    [("answer", False, "answer"), ("", True, None), ("checking", True, "checking")],
)
def test_http_completion_preserves_text_and_tool_proposals(
    bridge, text: str, propose: bool, expected_content: str | None
) -> None:
    client, executor, events = bridge
    executor.text = text
    executor.tool = propose
    response = client.post(
        "/v1/chat/completions", json={**BASE, "tools": [TOOL]} if propose else BASE
    )
    assert response.status_code == 200
    completion = response.json()
    assert completion["model"] == MODEL
    assert completion["choices"][0]["message"]["content"] == expected_content
    assert completion["choices"][0]["finish_reason"] == ("tool_calls" if propose else "stop")
    if propose:
        assert completion["choices"][0]["message"]["tool_calls"][0]["function"] == {
            "name": "lookup",
            "arguments": '{"id":1}',
        }
    else:
        assert "tool_calls" not in completion["choices"][0]["message"]
    assert completion["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }
    assert len(executor.requests) == 1
    assert [event[0] for event in events] == ["reserve", "ledger", "settle"]
    assert events[0] == ("reserve", "tenant-from-token", "user-from-token")
    assert events[1] == ("ledger", "answered", True)


@pytest.mark.parametrize("stream", [False, True])
def test_named_tool_options_reach_existing_governed_executor(bridge, stream):
    client, executor, events = bridge
    executor.tool = True
    choice = {"type": "function", "function": {"name": "lookup"}}
    response = client.post("/v1/chat/completions", json={
        **BASE, "tools": [TOOL], "tool_choice": choice,
        "parallel_tool_calls": False, "stream": stream,
    })
    assert response.status_code == 200
    assert len(executor.requests) == 1
    assert executor.requests[0].tool_choice.model_dump() == choice
    assert executor.requests[0].parallel_tool_calls is False
    assert [event[0] for event in events] == ["reserve", "ledger", "settle"]


@pytest.mark.parametrize("stream", [False, True])
def test_structured_option_reaches_existing_governed_executor(bridge, stream):
    client, executor, events = bridge
    executor.text = '{"ok":true}'
    response = client.post("/v1/chat/completions", json={**BASE,
        "response_format": {"type": "json_object"}, "stream": stream})
    assert response.status_code == 200
    assert executor.requests[0].response_format.type == "json_object"
    assert [event[0] for event in events] == ["reserve", "ledger", "settle"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("vision", [False, True])
def test_native_image_parts_reach_kernel_or_refuse_before_reservation(bridge, monkeypatch, stream, vision):
    client, executor, events = bridge
    executor.text = "fixture image answer"
    png = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aT2kAAAAASUVORK5CYII='
    parts = [{"type": "text", "text": "Describe"}, {"type": "image_url", "image_url": {"url": png}}]
    if not vision:
        engine = SimpleNamespace(capabilities=SimpleNamespace(modalities=("text",), semantic_streaming=True))
        monkeypatch.setattr(governed, "get_engine_registry", lambda: SimpleNamespace(engine_for=lambda *a: engine))
    response = client.post("/v1/chat/completions", json={"model": MODEL,
        "messages": [{"role": "user", "content": parts}], "stream": stream})
    if vision:
        assert response.status_code == 200
        projected = executor.requests[0].messages[0]
        assert [p.model_dump(exclude_none=True) for p in projected.content_parts] == parts
        assert [e[0] for e in events] == ["reserve", "ledger", "settle"]
    else:
        assert response.status_code == 422
        assert executor.requests == []
        assert events == []


def test_http_stream_reports_usage_once_after_terminal_tool_proposal(bridge) -> None:
    client, executor, events = bridge
    response = client.post(
        "/v1/chat/completions",
        json={**BASE, "tools": [TOOL], "stream": True, "stream_options": {"include_usage": True}},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.count("data: [DONE]") == 1
    chunks = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    assert [chunk["choices"][0]["delta"].get("content") for chunk in chunks[:-1]] == [
        "Hello ",
        "world",
        None,
    ]
    assert chunks[1]["choices"][0]["delta"]["tool_calls"][0]["id"] == "call-1"
    assert chunks[2]["choices"][0]["finish_reason"] == "tool_calls"
    assert [chunk["usage"] for chunk in chunks if "usage" in chunk] == [
        {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    ]
    assert len(executor.requests) == 1
    assert [event[0] for event in events] == ["reserve", "ledger", "settle"]


def test_tool_history_reaches_executor_in_order_without_gateway_execution(bridge) -> None:
    client, executor, events = bridge
    history = [
        {"role": "user", "content": "find item"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "prior-call",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"id":1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "prior-call", "content": "found"},
        {"role": "user", "content": "summarize"},
    ]
    executor.text = "The item was found."
    response = client.post(
        "/v1/chat/completions", json={"model": MODEL, "messages": history, "tools": [TOOL]}
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "The item was found."
    assert len(executor.requests) == 1
    sent = executor.requests[0]
    assert [message.role for message in sent.messages] == ["user", "assistant", "tool", "user"]
    assert sent.messages[1].tool_calls[0].id == "prior-call"
    assert sent.messages[1].tool_calls[0].function.arguments == '{"id":1}'
    assert sent.messages[2].tool_call_id == "prior-call"
    assert sent.messages[2].content == "found"
    assert sent.tools[0].function.name == "lookup"
    assert [event[0] for event in events] == ["reserve", "ledger", "settle"]


@pytest.mark.asyncio
async def test_cancelled_stream_closes_provider_before_settlement(bridge) -> None:
    _, _, events = bridge

    class ClosableExecutor(FakeExecutor):
        async def stream(self, request):
            try:
                yield TokenFrame(delta="partial")
                yield TokenFrame(done=True, finish_reason="stop")
            finally:
                events.append(("provider_closed",))

    request = ChatCompletionsRequest.model_validate({**BASE, "stream": True})
    frames, _, close_stream = await service.start_compatible_stream(
        request,
        tenant_id="tenant-from-token",
        user_id="user-from-token",
        model_identity=ModelIdentity(
            provider="openai", family=ModelFamily.OPENAI, variant="test-engine"
        ),
        executor=ClosableExecutor(),
    )
    assert (await anext(frames))[0].delta == "partial"
    await frames.aclose()
    await close_stream()
    assert [event[0] for event in events] == [
        "reserve",
        "provider_closed",
        "ledger",
        "settle",
    ]


def test_http_rejects_account_token_before_model_admission(monkeypatch) -> None:
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://api.youtab.io")
    app = FastAPI()
    app.include_router(routes.router)
    monkeypatch.setattr(
        routes, "resolve_assignable_engine", lambda *a, **k: pytest.fail("admission preceded auth")
    )
    account_token, _ = create_access_token(
        user_id="user-a", username="alice", role="viewer", tenant_id="tenant-a"
    )
    response = TestClient(app).post(
        "/v1/chat/completions",
        json=BASE,
        headers={"Authorization": f"Bearer {account_token}"},
    )
    assert response.status_code == 401


def test_http_unknown_model_never_reserves_or_dispatches(bridge, monkeypatch) -> None:
    client, executor, events = bridge
    from app.core.router import CognitivePurpose, ProviderConfigurationError

    def refuse(*_args, **_kwargs):
        raise ProviderConfigurationError(
            purpose=CognitivePurpose.INFERENCE, reason="assigned_engine_not_in_registry"
        )

    monkeypatch.setattr(routes, "resolve_assignable_engine", refuse)
    response = client.post("/v1/chat/completions", json=BASE)
    assert response.status_code == 404
    assert MODEL not in response.text
    assert executor.requests == []
    assert events == []
