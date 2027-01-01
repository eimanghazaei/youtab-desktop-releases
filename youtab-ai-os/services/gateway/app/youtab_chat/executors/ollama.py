"""``OllamaExecutor`` — one local executor with a selected provider wire codec.

Shared capability checks, budgeting and result normalization live in
``openai_compat``. Native mode translates only Ollama's HTTP/NDJSON protocol;
it never introduces another Engine, Agent runtime or fallback generation.
"""

from __future__ import annotations

import json
import os
from uuid import uuid4

import httpx

from .openai_compat import OpenAICompatExecutor

_DEFAULT_BASE_URL: str = "http://localhost:11434"
_BASE_URL_ENV: str = "OLLAMA_BASE_URL"

#: Opt-in to streamed usage accounting for the local runtime.
#:
#: The OpenAI-compatible streaming path can carry a final ``usage`` chunk
#: (``stream_options.include_usage``) so a streamed local turn reports
#: prompt/completion/total tokens instead of being structurally unmeasurable.
#: Every metered cloud provider on the shared adapter already sends it; the local
#: Ollama executor historically did NOT, because Ollama's OpenAI-compatible
#: surface has varied in whether it accepts ``stream_options`` and an older daemon
#: that rejects an unknown key would turn a metering improvement into an outage on
#: the one tier that is free. That risk is real ONLY on older daemons: verified
#: 2026-09-07 against Ollama 0.32.1, ``/v1/chat/completions`` honours
#: ``{"stream_options": {"include_usage": true}}`` and returns a terminal chunk with
#: ``prompt_tokens``/``completion_tokens``/``total_tokens``.
#:
#: So this stays a **deliberate opt-in, default OFF** — the default preserves the
#: previous behaviour with zero rollout risk, and a deployment on a known-good
#: Ollama enables streamed usage accounting by setting ``OLLAMA_STREAM_USAGE`` (an
#: ND capability improvement: usage_accounting on the local engine). An explicit
#: constructor argument overrides the env, mirroring ``base_url``.
#:
#: Policy semantics (two states today, deliberately):
#:
#: * **off** (default; env unset/falsey) — never send ``stream_options``. Byte-for-
#:   byte the previous behaviour; local streamed turns are recorded as estimates in
#:   the engine-call ledger, never as measured.
#: * **on** (env truthy, or ``stream_usage=True``) — send ``stream_options`` and
#:   record the provider's terminal ``usage`` chunk as measured. On a daemon that
#:   rejects the field the streaming request fails **visibly** (the provider error
#:   surfaces as :class:`ExecutorRuntimeError`) and is **never retried** — the shared
#:   executor has no fallback-retry path, so a rejected request cannot silently
#:   duplicate generation, tool calls, memory writes or billing.
#:
#: An ``auto`` state (probe the daemon version/capability and enable only when
#: support is established) is deliberately NOT implemented here: it needs a runtime
#: version-discovery mechanism the executor layer does not have; the exact Ollama
#: version at which ``stream_options`` became supported is not established (0.32.1 is
#: *verified good*, not a proven boundary), so any baked-in threshold would be a
#: guess; and the only safe unsupported-daemon behaviour — fail visibly, never retry
#: — is already what **on** does. A future ``auto`` belongs to a capability-discovery
#: change with its own review, not to this opt-in flag.
#:
#: Deployment wiring: the gateway container uses an explicit compose
#: ``environment:`` block, so this variable is declared in
#: ``docker-compose.production.yml`` (inherited by the blue/green slot overlay) and
#: ``docker-compose.dev.yml``; an undeclared variable never reaches the process
#: singleton and the control would be inert.
_STREAM_USAGE_ENV: str = "OLLAMA_STREAM_USAGE"
_TRUTHY: frozenset[str] = frozenset({"1", "true", "yes", "on"})


def _env_stream_usage_enabled() -> bool:
    return os.environ.get(_STREAM_USAGE_ENV, "").strip().lower() in _TRUTHY


class OllamaExecutor(OpenAICompatExecutor):
    """Local Ollama. No credential: the daemon is unauthenticated on-host."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        connect_timeout_s: float = 10.0,
        read_timeout_s: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
        stream_usage: bool | None = None,
        api_mode: str | None = None,
    ) -> None:
        # Streamed usage accounting: opt-in, default OFF (see _STREAM_USAGE_ENV).
        # ``stream_usage`` None -> read the env flag; a bool overrides the env, the
        # same precedence ``base_url`` uses. Non-streaming ``execute`` already reads
        # the provider's ``usage`` object unconditionally, so this flag governs ONLY
        # the streaming path — the one place a rejected ``stream_options`` field on an
        # older daemon could error. Local calls are always recorded in the engine-call
        # ledger; when this is off they are simply recorded as estimates.
        usage_stream_options = (
            _env_stream_usage_enabled() if stream_usage is None else bool(stream_usage)
        )
        super().__init__(
            base_url=base_url,
            base_url_env=_BASE_URL_ENV,
            default_base_url=_DEFAULT_BASE_URL,
            auth_token_env=None,
            connect_timeout_s=connect_timeout_s,
            read_timeout_s=read_timeout_s,
            transport=transport,
            usage_stream_options=usage_stream_options,
        )
        self._api_mode = api_mode or os.environ.get("OLLAMA_API_MODE", "compatible")
        if self._api_mode not in {"compatible", "native"}:
            raise ValueError("unsupported_ollama_api_mode")

    def _build_transport(self):
        if self._api_mode == "compatible":
            return super()._build_transport()
        # Native and compatible codecs share the same local-only destination,
        # proxy, redirect and TLS policy in the existing parent adapter.
        return _NativeChatTransport(self._transport or httpx.AsyncHTTPTransport())


def _native_request(payload):
    calls = {}
    messages = []
    for source in payload["messages"]:
        message = {"role": source["role"], "content": source.get("content") or ""}
        if isinstance(message["content"], list):
            parts, images = [], []
            for part in message["content"]:
                if part["type"] == "text":
                    parts.append(part["text"])
                elif part["type"] == "image_url":
                    url = part["image_url"]["url"]
                    if not url.startswith("data:image/") or ";base64," not in url:
                        raise ValueError("native_ollama_requires_inline_image")
                    images.append(url.split(";base64,", 1)[1])
                else:
                    raise ValueError("native_ollama_part_unsupported")
            message["content"] = "\n".join(parts)
            if images:
                message["images"] = images
        if source.get("tool_calls"):
            native_calls = []
            for call in source["tool_calls"]:
                function = dict(call["function"])
                if isinstance(function["arguments"], str):
                    function["arguments"] = json.loads(function["arguments"])
                calls[call["id"]] = function["name"]
                native_calls.append({"function": function})
            message["tool_calls"] = native_calls
        if source.get("tool_call_id"):
            if source["tool_call_id"] not in calls:
                raise ValueError("native_ollama_tool_correlation_missing")
            message["tool_name"] = calls[source["tool_call_id"]]
        messages.append(message)
    effort = payload.get("reasoning_effort", "none")
    body = {"model": payload["model"], "messages": messages, "stream": payload["stream"],
            "think": False if effort == "none" else True if payload["model"].startswith("qwen") else effort,
            "options": {"temperature": payload["temperature"], "num_predict": payload["max_tokens"]}}
    choice = payload.get("tool_choice")
    if choice not in (None, "auto", "none"):
        raise ValueError("native_ollama_tool_choice_unsupported")
    if payload.get("tools") and choice != "none":
        body["tools"] = payload["tools"]
    if payload.get("response_format"):
        fmt = payload["response_format"]
        if fmt["type"] == "json_object":
            body["format"] = "json"
        elif fmt["type"] == "json_schema":
            body["format"] = fmt["json_schema"]["schema"]
    return body


def _compatible_response(data, *, streaming=False):
    message = data.get("message", {})
    calls = [{"id": "call_" + uuid4().hex, "type": "function", "function": {
        "name": call["function"]["name"],
        "arguments": json.dumps(call["function"].get("arguments", {}), ensure_ascii=False),
    }} for call in message.get("tool_calls", [])]
    visible = {"role": "assistant", "content": message.get("content", "")}
    if calls:
        visible["tool_calls"] = [{"index": i, **call} for i, call in enumerate(calls)] if streaming else calls
    # Private provider thinking text never becomes visible answer content.
    if streaming and message.get("thinking"):
        visible["reasoning_content"] = "[redacted]"  # Existing heartbeat handling only.
    finish = "tool_calls" if calls else "length" if data.get("done_reason") == "length" else "stop"
    output = {"model": data.get("model"), "choices": [{"index": 0,
        "delta" if streaming else "message": visible,
        "finish_reason": finish if not streaming or data.get("done") else None}]}
    prompt, completion = data.get("prompt_eval_count"), data.get("eval_count")
    if type(prompt) is int and type(completion) is int and prompt >= 0 and completion >= 0:
        output["usage"] = {"prompt_tokens": prompt, "completion_tokens": completion,
                           "total_tokens": prompt + completion}
    return output


class _NativeChatStream(httpx.AsyncByteStream):
    def __init__(self, response):
        self.response = response
        self.call_index = 0

    async def __aiter__(self):
        finished = False
        async for line in self.response.aiter_lines():
            if not line:
                continue
            data = json.loads(line)
            if data.get("error"):
                raise httpx.ReadError("native_ollama_stream_error")
            converted = _compatible_response(data, streaming=True)
            choice = converted["choices"][0]
            for call in choice["delta"].get("tool_calls", []):
                call["index"] = self.call_index
                self.call_index += 1
            if data.get("done") and self.call_index:
                choice["finish_reason"] = "tool_calls"
            yield ("data: " + json.dumps(converted) + "\n\n").encode()
            if data.get("done"):
                finished = True
                yield b"data: [DONE]\n\n"
                break
        if not finished:
            raise httpx.ReadError("native_ollama_stream_incomplete")

    async def aclose(self):
        await self.response.aclose()


class _NativeChatTransport(httpx.AsyncBaseTransport):
    def __init__(self, transport):
        self.transport = transport

    async def handle_async_request(self, request):
        payload = json.loads(request.content)
        native = _native_request(payload)
        path = request.url.path
        suffix = "/v1/chat/completions" if path.endswith("/v1/chat/completions") else "/chat/completions"
        prefix = path[:-len(suffix)].removesuffix("/v1")
        forwarded = httpx.Request("POST", request.url.copy_with(path=prefix + "/api/chat"),
            headers={key:value for key,value in request.headers.items()
                     if key.lower() not in {"content-length","transfer-encoding"}},
            content=json.dumps(native).encode(),
            extensions=request.extensions)
        response = await self.transport.handle_async_request(forwarded)
        if not 200 <= response.status_code < 300:
            return response
        if payload["stream"]:
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  stream=_NativeChatStream(response))
        try:
            data = json.loads(await response.aread())
            if data.get("error"):
                return httpx.Response(502, json={"error": {"code": "native_ollama_error"}})
            if data.get("done") is not True:
                return httpx.Response(502, json={"error": {"code": "native_ollama_incomplete_response"}})
            return httpx.Response(200, json=_compatible_response(data))
        finally:
            await response.aclose()

    async def aclose(self):
        await self.transport.aclose()


__all__ = ["OllamaExecutor"]
