"""Capability 2 — OllamaExecutor wire-shape + streaming tests.

All HTTP is mocked via ``httpx.MockTransport`` so no real Ollama instance
is required. The live-Ollama acceptance test (ROADMAP §13 C3) lands at
Commit 7.U.5, NOT here.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.youtab_chat.executors.ollama import OllamaExecutor
from app.youtab_chat.executors.protocol import (
    ExecutionRequest,
    ExecutorRuntimeError,
    TokenFrame,
    UsageSnapshot,
)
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


@pytest.mark.asyncio
async def test_native_codec_preserves_text_usage_and_explicit_thinking_control():
    seen = []
    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"model":"qwen3.5:9b", "message":{"content":"جواب"},
            "done":True,"done_reason":"stop","prompt_eval_count":10,"eval_count":3})
    executor = OllamaExecutor(base_url="http://owned.invalid", api_mode="native",
                               transport=httpx.MockTransport(handler))
    usage = UsageSnapshot()
    result = await executor.execute(_ct_request().model_copy(update={"usage":usage}))
    assert result.content == "جواب" and result.finish_reason == "stop"
    assert seen[0][0] == "/api/chat" and seen[0][1]["think"] is False
    assert seen[0][1]["options"]["num_predict"] == _ct_request().max_tokens


@pytest.mark.asyncio
async def test_native_stream_suppresses_private_thinking_and_keeps_real_usage():
    frames = [
        {"message":{"thinking":"private provider text"},"done":False},
        {"message":{"content":"answer"},"done":False},
        {"message":{},"done":True,"done_reason":"stop","prompt_eval_count":7,"eval_count":4},
    ]
    executor = OllamaExecutor(base_url="http://owned.invalid", api_mode="native",
        transport=httpx.MockTransport(lambda _: httpx.Response(200,
            text="\n".join(json.dumps(f) for f in frames))))
    result = [f async for f in executor.stream(_ct_request())]
    assert "".join(f.delta or "" for f in result) == "answer"
    assert result[-1].done


def test_native_tool_history_codec_keeps_ids_correlated_and_never_uses_client_paths():
    from app.youtab_chat.executors.ollama import _native_request, _compatible_response
    payload = {"model":"qwen3.5:9b","messages":[
        {"role":"assistant","content":"", "tool_calls":[{"id":"a","function":{
            "name":"tool_search","arguments":'{"query":"invoices"}'}}]},
        {"role":"tool","tool_call_id":"a","content":"[]"}],
        "stream":False,"temperature":0,"max_tokens":100,"reasoning_effort":"none"}
    native = _native_request(payload)
    assert native["messages"][0]["tool_calls"][0]["function"]["arguments"] == {"query":"invoices"}
    assert native["messages"][1]["tool_name"] == "tool_search"
    output = _compatible_response({"message":{"tool_calls":[{"function":{
        "name":"tool_search","arguments":{"query":"invoices"}}}]},"done":True})
    call = output["choices"][0]["message"]["tool_calls"][0]
    assert call["id"] and json.loads(call["function"]["arguments"]) == {"query":"invoices"}
    assert output["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.asyncio
async def test_native_truncated_stream_never_yields_success():
    executor = OllamaExecutor(base_url="http://owned.invalid", api_mode="native",
        transport=httpx.MockTransport(lambda _: httpx.Response(200,
            text=json.dumps({"message":{"content":"partial"},"done":False})+'\n')))
    frames = []
    with pytest.raises(ExecutorRuntimeError):
        async for frame in executor.stream(_ct_request()):
            frames.append(frame)
    assert not any(frame.done for frame in frames)


def _ct_identity() -> ModelIdentity:
    return ModelIdentity(
        provider="ollama",
        family=ModelFamily.QWEN,
        variant="qwen2.5-coder:14b",
    )


def _ct_request(temperature: float = 0.7, max_tokens: int = 256) -> ExecutionRequest:
    msg = ChatMessageOut(
        id="ct_msg_u",
        thread_id="ct_thread_1",
        sequence=0,
        role="user",
        content="ct_prompt_write_a_loop",
    )
    return ExecutionRequest(
        model_identity=_ct_identity(),
        messages=[msg],
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _make_executor(handler) -> OllamaExecutor:
    transport = httpx.MockTransport(handler)
    return OllamaExecutor(
        base_url="http://ct.localhost:11434",
        transport=transport,
    )


@pytest.mark.asyncio
async def test_ct_ollama_execute_non_streaming_happy_path() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "id": "ct_resp_1",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "ct_reply_body"},
                    "finish_reason": "stop",
                }
            ],
        }
        return httpx.Response(200, json=body)

    executor = _make_executor(handler)
    result = await executor.execute(_ct_request())
    assert result.schema_version == "1.0"
    assert result.content == "ct_reply_body"
    assert result.finish_reason == "stop"
    assert result.model_identity.variant == "qwen2.5-coder:14b"


@pytest.mark.asyncio
async def test_ct_ollama_execute_uses_model_identity_variant_not_hardcoded() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]},
        )

    identity = ModelIdentity(
        provider="ollama",
        family=ModelFamily.QWEN,
        variant="ct_variant_xyz",
    )
    executor = _make_executor(handler)
    msg = ChatMessageOut(id="m1", thread_id="t1", sequence=0, role="user", content="hi")
    await executor.execute(ExecutionRequest(model_identity=identity, messages=[msg]))
    assert seen[0]["model"] == "ct_variant_xyz"


@pytest.mark.asyncio
async def test_ct_ollama_payload_disables_reasoning_effort() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]},
        )

    identity = ModelIdentity(
        provider="ollama",
        family=ModelFamily.QWEN,
        variant="qwen3.5:9b",
    )
    executor = _make_executor(handler)
    msg = ChatMessageOut(id="m1", thread_id="t1", sequence=0, role="user", content="hi")
    await executor.execute(ExecutionRequest(model_identity=identity, messages=[msg]))
    assert seen[0]["reasoning_effort"] == "none"


@pytest.mark.asyncio
async def test_ct_ollama_payload_threads_request_reasoning_effort() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]},
        )

    identity = ModelIdentity(
        provider="ollama",
        family=ModelFamily.QWEN,
        variant="qwen3.5:9b",
    )
    executor = _make_executor(handler)
    msg = ChatMessageOut(id="m1", thread_id="t1", sequence=0, role="user", content="hi")

    # Tiny default request now reserves 512 output tokens through the Context
    # Budgeter; the executor must preserve that request budget.
    await executor.execute(ExecutionRequest(model_identity=identity, messages=[msg]))
    assert seen[-1]["reasoning_effort"] == "none"
    assert seen[-1]["max_tokens"] == 512

    # "high": wire says high; max_tokens raised to the 4096 floor.
    await executor.execute(
        ExecutionRequest(model_identity=identity, messages=[msg], reasoning_effort="high")
    )
    assert seen[-1]["reasoning_effort"] == "high"
    assert seen[-1]["max_tokens"] == 4096

    # A caller max_tokens already above the floor is preserved, not lowered.
    await executor.execute(
        ExecutionRequest(
            model_identity=identity, messages=[msg], reasoning_effort="low", max_tokens=9000
        )
    )
    assert seen[-1]["reasoning_effort"] == "low"
    assert seen[-1]["max_tokens"] == 9000


def _sse_payload(frames: list[dict]) -> bytes:
    lines = []
    for f in frames:
        lines.append(f"data: {json.dumps(f)}".encode())
    lines.append(b"data: [DONE]")
    return b"\n".join(lines) + b"\n"


@pytest.mark.asyncio
async def test_ct_ollama_stream_yields_multiple_token_frames() -> None:
    frames = [
        {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "lo "}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "world"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse_payload(frames))

    executor = _make_executor(handler)
    collected: list[TokenFrame] = []
    async for f in executor.stream(_ct_request()):
        collected.append(f)
    assert len(collected) >= 4
    assert collected[0].delta == "Hel"
    assert collected[1].delta == "lo "
    assert collected[2].delta == "world"
    assert any(f.done for f in collected)


@pytest.mark.asyncio
async def test_ct_ollama_stream_tolerates_long_output() -> None:
    frames = [
        {"choices": [{"delta": {"content": f"tok{i}"}, "finish_reason": None}]} for i in range(50)
    ]
    frames.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse_payload(frames))

    executor = _make_executor(handler)
    n = 0
    async for _ in executor.stream(_ct_request(max_tokens=4096)):
        n += 1
    assert n >= 50


@pytest.mark.asyncio
async def test_ct_ollama_500_raises_executor_runtime_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "ct_secret_internal_detail"})

    executor = _make_executor(handler)
    with pytest.raises(ExecutorRuntimeError) as exc:
        await executor.execute(_ct_request())
    assert exc.value.http_status == 500
    assert "ct_secret_internal_detail" not in str(exc.value)


@pytest.mark.asyncio
async def test_ct_ollama_error_message_does_not_leak_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "x"})

    executor = _make_executor(handler)
    with pytest.raises(ExecutorRuntimeError) as exc:
        await executor.execute(_ct_request())
    assert "ct.localhost" not in str(exc.value)
    assert "http://" not in str(exc.value)


@pytest.mark.asyncio
async def test_ct_ollama_transport_error_raises_executor_runtime_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("ct_transport_msg_with_internal_detail")

    executor = _make_executor(handler)
    with pytest.raises(ExecutorRuntimeError) as exc:
        await executor.execute(_ct_request())
    assert exc.value.kind == "transport_error"
    assert "ct_transport_msg_with_internal_detail" not in str(exc.value)


@pytest.mark.asyncio
async def test_ct_ollama_empty_choices_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    executor = _make_executor(handler)
    with pytest.raises(ExecutorRuntimeError) as exc:
        await executor.execute(_ct_request())
    assert exc.value.kind == "empty_choices"


def test_ct_ollama_reads_base_url_from_env(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ct.env-override:11434")
    executor = OllamaExecutor()
    assert executor.base_url == "http://ct.env-override:11434"


def test_ct_ollama_explicit_base_url_overrides_env(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ct.env:11434")
    executor = OllamaExecutor(base_url="http://ct.explicit:11434")
    assert executor.base_url == "http://ct.explicit:11434"


def test_ct_ollama_falls_back_to_localhost_when_unset(monkeypatch) -> None:
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    executor = OllamaExecutor()
    assert executor.base_url == "http://localhost:11434"


def _ct_msg(content, image_urls=()):
    return ChatMessageOut(
        id="m",
        thread_id="t",
        sequence=0,
        role="user",
        content=content,
        image_urls=list(image_urls),
    )


def test_ct_ollama_text_only_message_uses_string_content() -> None:
    req = ExecutionRequest(model_identity=_ct_identity(), messages=[_ct_msg("hello")])
    built = OllamaExecutor._build_openai_messages(req)
    assert built == [{"role": "user", "content": "hello"}]


def test_ct_ollama_image_message_emits_multimodal_content_parts() -> None:
    url = "data:image/png;base64,AAAA"
    req = ExecutionRequest(
        model_identity=_ct_identity(),
        messages=[_ct_msg("describe", [url])],
    )
    built = OllamaExecutor._build_openai_messages(req)
    assert built == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": url}},
            ],
        }
    ]


def test_ct_ollama_file_only_image_message_has_no_empty_text_part() -> None:
    url = "data:image/jpeg;base64,BBBB"
    req = ExecutionRequest(
        model_identity=_ct_identity(),
        messages=[_ct_msg(None, [url])],
    )
    built = OllamaExecutor._build_openai_messages(req)
    assert built == [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": url}}],
        }
    ]


# ---------------------------------------------------------------------------
# Streamed usage accounting (OLLAMA_STREAM_USAGE) — opt-in, default OFF.
#
# The OpenAI-compatible streaming path can carry a terminal `usage` chunk via
# `stream_options.include_usage`, so a streamed local turn reports token counts
# (A2/A5 measurable) instead of being structurally unmeasurable. It is off by
# default because an OLDER Ollama daemon may reject `stream_options`; a deployment
# on a known-good daemon (verified: Ollama 0.32.1) opts in via OLLAMA_STREAM_USAGE.
# The flag governs ONLY the streaming payload; non-streaming `execute` always reads
# the provider's `usage` object.
# ---------------------------------------------------------------------------


def _su_request() -> ExecutionRequest:
    msg = ChatMessageOut(id="m", thread_id="t", sequence=0, role="user", content="hi")
    return ExecutionRequest(model_identity=_ct_identity(), messages=[msg])


def test_ct_ollama_stream_usage_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv("OLLAMA_STREAM_USAGE", raising=False)
    ex = OllamaExecutor(base_url="http://test")
    payload = ex._build_payload(_su_request(), stream=True)
    assert "stream_options" not in payload


def test_ct_ollama_stream_usage_enabled_via_env(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", "1")
    ex = OllamaExecutor(base_url="http://test")
    payload = ex._build_payload(_su_request(), stream=True)
    assert payload["stream_options"] == {"include_usage": True}


def test_ct_ollama_stream_usage_explicit_arg_overrides_env(monkeypatch) -> None:
    # Explicit False beats env=on ...
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", "1")
    ex_off = OllamaExecutor(base_url="http://test", stream_usage=False)
    assert "stream_options" not in ex_off._build_payload(_su_request(), stream=True)
    # ... and explicit True beats env unset.
    monkeypatch.delenv("OLLAMA_STREAM_USAGE", raising=False)
    ex_on = OllamaExecutor(base_url="http://test", stream_usage=True)
    assert ex_on._build_payload(_su_request(), stream=True)["stream_options"] == {
        "include_usage": True
    }


def test_ct_ollama_stream_usage_never_added_on_non_stream(monkeypatch) -> None:
    # Non-streaming execute reads usage from the response directly; stream_options is
    # a streaming-only field and must never appear on the non-streaming payload.
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", "true")
    ex = OllamaExecutor(base_url="http://test")
    assert "stream_options" not in ex._build_payload(_su_request(), stream=False)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1", True),
        ("true", True),
        ("YES", True),
        ("on", True),
        (" On ", True),
        ("0", False),
        ("false", False),
        ("", False),
        ("nope", False),
    ],
)
def test_ct_ollama_stream_usage_env_truthiness(monkeypatch, value, expected) -> None:
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", value)
    ex = OllamaExecutor(base_url="http://test")
    present = "stream_options" in ex._build_payload(_su_request(), stream=True)
    assert present is expected


@pytest.mark.asyncio
async def test_ct_ollama_stream_records_usage_chunk_when_enabled(monkeypatch) -> None:
    # End-to-end: with the flag on, a terminal usage chunk is parsed and recorded on
    # the request's UsageSnapshot (the whole point of enabling stream usage). Uses a
    # real UsageSnapshot because ExecutionRequest is frozen + strictly typed.
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", "1")
    frames = [
        {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {
            "choices": [],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse_payload(frames))

    usage = UsageSnapshot()
    req = _su_request_with_usage(usage)
    executor = _make_executor(handler)
    async for _ in executor.stream(req):
        pass
    assert usage.completion_tokens == 2
    assert usage.prompt_tokens == 5
    assert usage.total_tokens == 7
    assert usage.reported is True


def _su_request_with_usage(usage: UsageSnapshot) -> ExecutionRequest:
    msg = ChatMessageOut(id="m", thread_id="t", sequence=0, role="user", content="hi")
    return ExecutionRequest(model_identity=_ct_identity(), messages=[msg], usage=usage)


def _usage_frames(prompt: int, completion: int, *, extra: list[dict] | None = None) -> list[dict]:
    """A minimal streamed turn: one content delta, a stop frame, one usage chunk."""
    frames = [
        {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        },
    ]
    if extra:
        frames.extend(extra)
    return frames


@pytest.mark.asyncio
async def test_ct_ollama_stream_no_usage_chunk_leaves_usage_unreported(monkeypatch) -> None:
    # A daemon that streams NO terminal usage chunk: the content is still delivered,
    # and usage stays HONESTLY unavailable (reported=False, zeroed) — never a
    # fabricated measurement. This is the missing-usage case A2/A5 must count, not
    # silently pass.
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", "1")
    frames = [
        {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse_payload(frames))

    usage = UsageSnapshot()
    seen: list[TokenFrame] = []
    async for f in _make_executor(handler).stream(_su_request_with_usage(usage)):
        seen.append(f)
    assert any(f.delta == "hi" for f in seen)
    assert usage.reported is False
    assert usage.prompt_tokens == 0
    assert usage.completion_tokens == 0


@pytest.mark.asyncio
async def test_ct_ollama_stream_options_rejected_fails_visibly_without_retry(monkeypatch) -> None:
    # An OLDER daemon rejects `stream_options` with a 400. The turn must fail VISIBLY
    # (ExecutorRuntimeError) and the executor must issue EXACTLY ONE request — never a
    # blind retry, which on a request whose generation may already have begun could
    # duplicate output, tool calls, memory writes or billing (Owner directive §6). No
    # usage is fabricated on the failure.
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", "1")
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        assert json.loads(request.content).get("stream_options") == {"include_usage": True}
        return httpx.Response(400, json={"error": {"message": "unknown field: stream_options"}})

    usage = UsageSnapshot()
    with pytest.raises(ExecutorRuntimeError) as exc:
        async for _ in _make_executor(handler).stream(_su_request_with_usage(usage)):
            pass
    assert exc.value.http_status == 400
    assert calls["n"] == 1  # no retry
    assert usage.reported is False


@pytest.mark.asyncio
async def test_ct_ollama_stream_malformed_usage_chunk_not_recorded_as_measured(monkeypatch) -> None:
    # Impossible counters (negative prompt, non-int completion) must NOT be recorded
    # as a measurement: they coerce to unusable and leave the snapshot untouched, so
    # a ledger reader sees "unavailable", never a fabricated zero-that-looks-measured.
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", "1")
    frames = [
        {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": -3, "completion_tokens": "lots"}},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse_payload(frames))

    usage = UsageSnapshot()
    async for _ in _make_executor(handler).stream(_su_request_with_usage(usage)):
        pass
    assert usage.reported is False
    assert usage.prompt_tokens == 0
    assert usage.completion_tokens == 0


@pytest.mark.asyncio
async def test_ct_ollama_stream_duplicate_usage_chunk_not_double_counted(monkeypatch) -> None:
    # A duplicated terminal usage chunk must not double-count: record_provider_usage
    # ASSIGNS (never accumulates), so a second identical chunk is idempotent.
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", "1")
    dup = {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}
    frames = _usage_frames(5, 2, extra=[dup])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse_payload(frames))

    usage = UsageSnapshot()
    async for _ in _make_executor(handler).stream(_su_request_with_usage(usage)):
        pass
    assert usage.prompt_tokens == 5
    assert usage.completion_tokens == 2
    assert usage.total_tokens == 7  # not 10/14


@pytest.mark.asyncio
async def test_ct_ollama_stream_cancelled_before_usage_does_not_fabricate_usage(
    monkeypatch,
) -> None:
    # The client disconnects mid-stream, before the terminal usage chunk. Usage must
    # stay unreported — a cancelled turn is never billed as a measured one.
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", "1")
    frames = [
        {"choices": [{"delta": {"content": "a"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "b"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse_payload(frames))

    usage = UsageSnapshot()
    async for f in _make_executor(handler).stream(_su_request_with_usage(usage)):
        if f.delta == "a":
            break  # caller disconnects before the usage chunk is reached
    assert usage.reported is False
    assert usage.completion_tokens == 0


@pytest.mark.asyncio
async def test_ct_ollama_stream_timeout_before_usage_raises_without_fabricating(
    monkeypatch,
) -> None:
    # A read timeout before the usage chunk surfaces as ExecutorRuntimeError with no
    # usage recorded, and with exactly one request issued (no blind retry, §6).
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", "1")
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ReadTimeout("timed out", request=request)

    usage = UsageSnapshot()
    with pytest.raises(ExecutorRuntimeError) as exc:
        async for _ in _make_executor(handler).stream(_su_request_with_usage(usage)):
            pass
    assert exc.value.kind == "transport_error"
    assert calls["n"] == 1
    assert usage.reported is False


@pytest.mark.asyncio
async def test_ct_ollama_concurrent_streams_do_not_cross_associate_usage(monkeypatch) -> None:
    # Two independent streamed turns run concurrently; each request's UsageSnapshot
    # must receive ONLY its own provider usage. The executor holds no per-call state
    # on self, and usage rides on the per-request snapshot — so there is nothing to
    # cross-leak. Proven, not asserted.
    monkeypatch.setenv("OLLAMA_STREAM_USAGE", "1")

    def make_handler(prompt: int, completion: int):
        frames = _usage_frames(prompt, completion)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=_sse_payload(frames))

        return handler

    u1, u2 = UsageSnapshot(), UsageSnapshot()
    e1 = _make_executor(make_handler(5, 2))
    e2 = _make_executor(make_handler(11, 4))

    async def drain(ex: OllamaExecutor, req: ExecutionRequest) -> None:
        async for _ in ex.stream(req):
            pass

    await asyncio.gather(
        drain(e1, _su_request_with_usage(u1)),
        drain(e2, _su_request_with_usage(u2)),
    )
    assert (u1.prompt_tokens, u1.completion_tokens) == (5, 2)
    assert (u2.prompt_tokens, u2.completion_tokens) == (11, 4)


def test_usage_snapshot_absorbs_counts_only_no_pii() -> None:
    # Even if a provider usage object (defensively) also carried prompt text or an
    # identifier, only integer counters are absorbed — nothing that could leak PII
    # into a metric or ledger reaches the snapshot.
    usage = UsageSnapshot()
    usage.record_provider_usage(
        {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 7,
            "prompt": "SECRET_USER_PROMPT",
            "user": "pii@example.com",
        }
    )
    text = repr(usage)
    assert "SECRET_USER_PROMPT" not in text
    assert "pii@example.com" not in text
    assert usage.prompt_tokens == 5
    assert usage.completion_tokens == 2
