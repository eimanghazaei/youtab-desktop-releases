"""Tool proposals cross the existing executor wire without tool execution."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.youtab_chat.executors.openai_compat import OpenAICompatExecutor
from app.youtab_chat.executors.protocol import ExecutionRequest, ExecutorRuntimeError
from app.youtab_chat.limits import MAX_MESSAGE_CONTENT_LENGTH
from app.youtab_chat.schemas import ChatMessageOut


@pytest.fixture(autouse=True)
def _owned_mock_runtime_origins(monkeypatch):
    """The wire fixtures are explicitly approved private peers, never a policy bypass."""
    import socket
    original=socket.getaddrinfo
    names={"test","owned.invalid","ct.localhost"}
    monkeypatch.setenv("SIMORGH_LOCAL_MODEL_ORIGINS",
        "http://test,http://owned.invalid,http://ct.localhost:11434")
    def resolve(host,port,*args,**kwargs):
        if host in names:
            return [(socket.AF_INET,socket.SOCK_STREAM,6,"",("127.0.0.1",port))]
        return original(host,port,*args,**kwargs)
    monkeypatch.setattr(socket,"getaddrinfo",resolve)

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Find a record",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
    },
}
CALL = {
    "id": "call-1",
    "type": "function",
    "function": {"name": "lookup", "arguments": '{"key":"a"}'},
}


def _request(
    *, tools: bool = True, history: bool = False, tool_choice: str | None = "auto"
) -> ExecutionRequest:
    messages = [ChatMessageOut(id="u", thread_id="t", sequence=0, role="user", content="Find a")]
    if history:
        messages.extend(
            [
                ChatMessageOut(
                    id="a",
                    thread_id="t",
                    sequence=1,
                    role="assistant",
                    content=None,
                    tool_calls=[CALL],
                ),
                ChatMessageOut(
                    id="r",
                    thread_id="t",
                    sequence=2,
                    role="tool",
                    content="found",
                    tool_call_id="call-1",
                ),
            ]
        )
    return ExecutionRequest(
        model_identity=ModelIdentity(
            provider="ollama", family=ModelFamily.QWEN, variant="qwen_coder_7b"
        ),
        messages=messages,
        tools=[TOOL] if tools else [],
        tool_choice=tool_choice if tools else None,
    )


def _executor(response: dict | str, sent: list[dict]) -> OpenAICompatExecutor:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if isinstance(response, str):
            return httpx.Response(200, text=response, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=response)

    return OpenAICompatExecutor(base_url="http://test", transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("body", [
    "", ": keepalive\n\n", "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hidden\"}}]}\n\n",
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}}]}\n\n',
])
def test_stream_without_provider_terminal_fails_explicitly(body):
    sent = []
    frames = []
    async def drain():
        async for frame in _executor(body, sent).stream(_request()):
            frames.append(frame)
    with pytest.raises(ExecutorRuntimeError) as error:
        asyncio.run(drain())
    assert error.value.kind == "stream_incomplete"
    assert len(sent) == 1
    assert not any(frame.done for frame in frames)
    assert all("hidden" not in frame.delta for frame in frames)
    if "partial" in body:
        assert [frame.delta for frame in frames] == ["partial"]


@pytest.mark.parametrize("terminal", [
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
    'data: [DONE]\n\n',
])
def test_stream_preserves_existing_terminal_variants(terminal):
    body = 'data: {"choices":[{"delta":{"content":"complete"}}]}\n\n' + terminal
    async def drain():
        return [frame async for frame in _executor(body, []).stream(_request(tools=False))]
    frames = asyncio.run(drain())
    assert [frame.delta for frame in frames if frame.delta] == ["complete"]
    assert sum(frame.done for frame in frames) == 1


def test_tool_request_and_history_use_openai_wire_without_executing_tools() -> None:
    sent: list[dict] = []
    response = {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}
    result = asyncio.run(_executor(response, sent).execute(_request(history=True)))
    assert result.content == "done"
    body = sent[0]
    assert body["tools"] == [TOOL]
    assert body["tool_choice"] == "auto"
    assert body["messages"][1] == {"role": "assistant", "content": None, "tool_calls": [CALL]}
    assert body["messages"][2] == {"role": "tool", "tool_call_id": "call-1", "content": "found"}


@pytest.mark.parametrize("stream", [False, True])
def test_developer_role_preserved_on_both_payload_paths(stream):
    req = _request()
    directive = ChatMessageOut(id="d", thread_id="t", sequence=0,
                               role="developer", content="Use approved lookup only")
    request = ExecutionRequest(**{**req.model_dump(exclude={"usage"}), "messages": [directive, *req.messages]})
    payload = _executor({}, [])._build_payload(request, stream=stream)
    assert payload["messages"][0] == {"role": "developer", "content": "Use approved lookup only"}
    assert payload["stream"] is stream


def test_nonstream_tool_proposal_is_preserved() -> None:
    sent: list[dict] = []
    second = {**CALL, "id": "call-2", "function": {"name": "lookup", "arguments": '{"key":"b"}'}}
    response = {
        "choices": [
            {
                "message": {"content": None, "tool_calls": [CALL, second]},
                "finish_reason": "tool_calls",
            }
        ]
    }
    result = asyncio.run(_executor(response, sent).execute(_request()))
    assert result.content == ""
    assert result.finish_reason == "tool_calls"
    assert [call.model_dump() for call in result.tool_calls] == [CALL, second]
    assert len(sent) == 1, "the executor only makes the model HTTP call"


def test_unrequested_or_malformed_tool_proposals_fail_closed() -> None:
    for call, requested in [(CALL, False), ({"id": "call-1", "type": "function"}, True)]:
        response = {"choices": [{"message": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
        with pytest.raises(ExecutorRuntimeError):
            asyncio.run(_executor(response, []).execute(_request(tools=requested)))
    for response in (
        {"choices": [{"message": {"tool_calls": {}}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"tool_calls": [CALL]}, "finish_reason": "stop"}]},
    ):
        with pytest.raises(ExecutorRuntimeError):
            asyncio.run(_executor(response, []).execute(_request()))


def test_tool_choice_required_and_none_are_enforced() -> None:
    answer = {"choices": [{"message": {"content": "text"}, "finish_reason": "stop"}]}
    with pytest.raises(ExecutorRuntimeError, match="required_tool_call_missing"):
        asyncio.run(_executor(answer, []).execute(_request(tool_choice="required")))
    proposed = {"choices": [{"message": {"tool_calls": [CALL]}, "finish_reason": "tool_calls"}]}
    with pytest.raises(ExecutorRuntimeError, match="unexpected_tool_calls"):
        asyncio.run(_executor(proposed, []).execute(_request(tool_choice="none")))


def test_registry_denies_tools_for_engine_without_tool_capability() -> None:
    # Qwen3.5:9b was already admitted with tool support in the dirty Registry
    # before this unit. Keep the negative assertion against an ACTUAL existing
    # non-tool Engine; do not falsify a capability or weaken the refusal.
    from app.engine_registry import get_engine_registry
    assert not get_engine_registry().engine_for("ollama","qwen2.5-coder:14b").capabilities.tool_calling
    request = _request().model_copy(
        update={
            "model_identity": ModelIdentity(
                provider="ollama", family=ModelFamily.QWEN, variant="qwen2.5-coder:14b"
            )
        }
    )
    with pytest.raises(ExecutorRuntimeError, match="tool_capability_unavailable"):
        OpenAICompatExecutor(base_url="http://test")._build_payload(request, stream=False)


def test_stream_preserves_tool_call_fragments_and_terminal_frame() -> None:
    chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": ""},
                            },
                            {
                                "index": 0,
                                "id": "call-2",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": ""},
                            },
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "function": {"name": "lookup", "arguments": '{"key":"a"}'},
                            },
                            {"index": 0, "id": "call-2", "function": {"arguments": '{"key":"b"}'}},
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        },
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    body = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"

    sent: list[dict] = []

    async def collect():
        return [frame async for frame in _executor(body, sent).stream(_request())]

    frames = asyncio.run(collect())
    assert len(frames) == 3
    assert frames[0].tool_call_deltas[0].id == "call-1"
    assert frames[0].tool_call_deltas[1].id == "call-2"
    assert [delta.index for delta in frames[0].tool_call_deltas] == [0, 1]
    assert frames[1].tool_call_deltas[0].function.arguments == '{"key":"a"}'
    assert frames[1].tool_call_deltas[1].function.arguments == '{"key":"b"}'
    assert frames[2].done and frames[2].finish_reason == "tool_calls"
    assert len(sent) == 1, "streaming does not execute tool proposals"


def test_stream_refuses_unsolicited_tool_calls() -> None:
    chunk = {
        "choices": [
            {"delta": {"tool_calls": [{"index": 0, "id": "call-1"}]}, "finish_reason": None}
        ]
    }
    body = "data: " + json.dumps(chunk) + "\n\n"

    async def collect():
        return [frame async for frame in _executor(body, []).stream(_request(tools=False))]

    with pytest.raises(ExecutorRuntimeError, match="unexpected_tool_calls"):
        asyncio.run(collect())


def test_stream_refuses_incomplete_tool_proposal() -> None:
    chunks = [
        {
            "choices": [
                {
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]},
                    "finish_reason": None,
                }
            ]
        },
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    body = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)

    async def collect():
        return [frame async for frame in _executor(body, []).stream(_request())]

    with pytest.raises(ExecutorRuntimeError, match="malformed_tool_calls"):
        asyncio.run(collect())


def test_stream_required_tool_choice_refuses_text_only_completion() -> None:
    body = 'data: {"choices":[{"delta":{"content":"text"},"finish_reason":null}]}\n\n'
    body += 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'

    async def collect():
        return [
            frame async for frame in _executor(body, []).stream(_request(tool_choice="required"))
        ]

    with pytest.raises(ExecutorRuntimeError, match="required_tool_call_missing"):
        asyncio.run(collect())


def test_reused_raw_index_without_id_refuses_ambiguous_fragment() -> None:
    chunks = [
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call-1"}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call-2"}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}}]},
    ]
    body = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)

    async def collect():
        return [frame async for frame in _executor(body, []).stream(_request())]

    with pytest.raises(ExecutorRuntimeError, match="ambiguous_tool_call_delta"):
        asyncio.run(collect())


def test_stream_caps_cumulative_tool_arguments_before_terminal_validation() -> None:
    fragment = "x" * (MAX_MESSAGE_CONTENT_LENGTH // 2 + 1)
    chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "function": {"name": "lookup", "arguments": fragment},
                            }
                        ]
                    }
                }
            ]
        },
        {
            "choices": [
                {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": fragment}}]}}
            ]
        },
    ]
    body = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)

    async def collect():
        return [frame async for frame in _executor(body, []).stream(_request())]

    with pytest.raises(ExecutorRuntimeError, match="tool_arguments_too_long"):
        asyncio.run(collect())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("case, expected", [
    ("valid", None), ("parallel-allowed", None), ("unknown", "unknown_tool_proposal"),
    ("wrong-selected", "selected_tool_mismatch"),
    ("no-selected", "required_tool_call_missing"),
    ("parallel-forbidden", "parallel_tool_calls_forbidden"),
])
def test_client_tool_selection_is_enforced_before_successful_terminal(stream, case, expected):
    second_tool = {**TOOL, "function": {**TOOL["function"], "name": "other"}}
    choice = {"type": "function", "function": {"name": "lookup"}}
    req = _request()
    request = ExecutionRequest(**{
        **req.model_dump(exclude={"usage"}), "tools": [TOOL, second_tool],
        "tool_choice": choice, "parallel_tool_calls": case == "parallel-allowed",
    })
    calls = [CALL]
    if case in ("unknown", "wrong-selected"):
        calls = [{**CALL, "function": {**CALL["function"], "name": "invented" if case == "unknown" else "other"}}]
    elif case == "no-selected":
        calls = []
    elif case in ("parallel-forbidden", "parallel-allowed"):
        calls = [CALL, {**CALL, "id": "call-2"}]
    reason = "tool_calls" if calls else "stop"
    if stream:
        chunks = [{"choices": [{"delta": {"tool_calls": [{"index": i, **c} for i, c in enumerate(calls)]}}]}]
        chunks += [{"choices": [{"delta": {}, "finish_reason": reason}]}]
        response = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
    else:
        response = {"choices": [{"message": {"content": "", "tool_calls": calls}, "finish_reason": reason}]}
    sent = []
    seen = []
    async def run():
        executor = _executor(response, sent)
        if stream:
            async for frame in executor.stream(request):
                seen.append(frame)
        else:
            return await executor.execute(request)
    if expected:
        with pytest.raises(ExecutorRuntimeError, match=expected):
            asyncio.run(run())
        assert not any(frame.done for frame in seen)
    else:
        result = asyncio.run(run())
        assert (seen[-1].finish_reason if stream else result.finish_reason) == "tool_calls"
    assert sent[0]["tool_choice"] == choice
    assert sent[0]["parallel_tool_calls"] is (case == "parallel-allowed")
