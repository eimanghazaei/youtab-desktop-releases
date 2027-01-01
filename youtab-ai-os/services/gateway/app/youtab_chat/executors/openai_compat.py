"""``OpenAICompatExecutor`` — the shared OpenAI-compatible chat executor.

Extracted from the original OllamaExecutor so a second OpenAI-compatible
provider (Z.ai / GLM) reuses the SAME prompt shaping, multimodal part
building and SSE parsing rather than a parallel copy. ``OllamaExecutor``
is now a thin configured subclass in ``ollama.py``.

Original module docstring follows.

``OllamaExecutor`` — Layer-1's only concrete executor for Cap 2.

OpenAI-compatible chat-completions wire shape (Ollama >= 0.4 exposes
``/v1/chat/completions`` alongside the legacy ``/api/generate``). Cap 2
uses the OpenAI-compatible path so the same wire shape works for
future Gemma 4 / Qwen variants / any other local open-weight Ollama
can serve — and so the cloud-side OpenAI executor (future) can share
the prompt-shaping code.

This executor does NOT modify any existing Ollama code under
``app/core/router.py`` or ``app/providers/``. Those are intentionally
left in place for the legacy non-streaming chat path.

OWASP discipline:

* **A05.** Endpoint URL is read from ``OLLAMA_BASE_URL`` env var with a
  safe local default. URL is NEVER echoed into error messages or logs.
* **A09.** Error path raises :class:`ExecutorRuntimeError` carrying ONLY
  HTTP status + provider + variant. Response body is NEVER attached to
  the error or logged. Request body (which contains user prompts → PII)
  is NEVER logged.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator, Callable
from typing import NamedTuple

import httpx
from app.engine_registry import get_engine_registry
from jsonschema import Draft202012Validator
from referencing import Registry

from ..limits import MAX_MESSAGE_CONTENT_LENGTH
from .protocol import (
    MAX_EXECUTOR_OUTPUT_LENGTH,
    ExecutionRequest,
    ExecutionResult,
    ExecutorRuntimeError,
    JsonObjectFormat,
    NamedToolChoice,
    TokenFrame,
    ToolCall,
    UsageRecordOutcome,
)

log = logging.getLogger(__name__)

# Provider/model payload overrides, applied ONLY at this boundary.
#
# ExecutionRequest stays provider-neutral by design: callers express intent
# (temperature, max_tokens) without knowing which engine will serve it. Some
# providers then reject values that are perfectly legal elsewhere. Proven live
# 2026-07-27, Moonshot kimi-k3 with temperature 0.2:
#
#     HTTP 400 {"error": {"message": "invalid temperature: only 0.6 is
#                          allowed for this model", ...}}
#
# Keyed on (provider, variant) rather than provider alone, because sibling
# models on the same provider do NOT share the constraint — kimi-k2.7-code
# accepts a range, so a provider-wide override would silently degrade it.
# Entries are added only with a documented provider contract behind them.
_PAYLOAD_OVERRIDES: dict[tuple[str, str], dict[str, object]] = {
    ("moonshot", "kimi-k3"): {"temperature": 0.6},
}


_DEFAULT_BASE_URL: str = "http://localhost:11434"
_DEFAULT_BASE_URL_ENV: str = "OLLAMA_BASE_URL"
_OPENAI_COMPAT_PATH: str = "/v1/chat/completions"

# Reasoning models (e.g. qwen3.5:9b) served over the OpenAI-compat
# ``/v1/chat/completions`` endpoint stream their chain-of-thought in the
# ``reasoning`` delta field and leave ``content`` EMPTY until reasoning ends —
# unconstrained, that can consume the whole token budget and yield a blank
# assistant turn (observed live: 1243 reasoning chars, 0 content). Constraining
# ``reasoning_effort`` to "none" makes the model emit its answer directly in
# ``content`` (the engine path achieves the same with Ollama's ``think: False``;
# the OpenAI-compat endpoint ignores ``think`` but honours ``reasoning_effort``).
#
# The level is now a PER-REQUEST parameter (``ExecutionRequest.reasoning_effort``,
# one of "none" | "low" | "medium" | "high"), defaulting to "none". A calling UI
# lets the user pick it per message. Non-reasoning models ignore the field.
# "none" keeps raw chain-of-thought off user surfaces by default (ADR-0020 L1:
# visible reasoning can leak the underlying model identity); higher levels are
# an explicit, per-request opt-in.
#
# Budget note: on this endpoint the hidden ``reasoning`` phase is drawn from the
# same ``max_tokens`` completion budget BEFORE any visible ``content``. A small
# cap (the 2048 default) is fine for "none" but is fully consumed by the
# reasoning phase at higher levels, yielding an empty answer (observed live).
# So for non-"none" levels we raise ``max_tokens`` to this floor, giving the
# visible answer room after reasoning. 4096 is chosen to still complete within
# the 300s read timeout at this model's ~15 tok/s (a larger floor risks a
# timeout on pathologically long reasoning rather than a shorter answer).
_REASONING_MAX_TOKENS_FLOOR: int = 4096


class OpenAICompatExecutor:
    """Local Ollama executor over the OpenAI-compatible chat endpoint.

    Constructed once per process (registered at import time in
    :mod:`.registry`). The HTTP client is created per-call so timeouts
    cannot leak across requests; reuse is a Cap 3 perf concern.
    """

    #: This adapter calls a model over the wire. Declared positively because
    #: ``app.core.router.require_inference_capable`` denies by default: an
    #: execution object that does not claim to perform inference is refused at
    #: the dispatch seam. The stub that was serving production for months was
    #: distinguishable from a real adapter only by reading its method body, so
    #: the claim is now an attribute a guard can check.
    performs_inference = True

    def __init__(
        self,
        *,
        base_url: str | None = None,
        base_url_env: str = _DEFAULT_BASE_URL_ENV,
        default_base_url: str = _DEFAULT_BASE_URL,
        auth_token_env: str | None = None,
        auth_token_provider: Callable[[], str | None] | None = None,
        connect_timeout_s: float = 10.0,
        read_timeout_s: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
        usage_stream_options: bool = True,
    ) -> None:
        # If caller doesn't pass an explicit base_url, fall back to the env
        # var (deployment override) and then to a safe local default. The
        # env var path keeps the URL out of source code per OWASP A05.
        self._base_url: str = base_url or os.environ.get(base_url_env) or default_base_url
        # Only the NAME of the credential env var is held here; the value is
        # read at request time and never stored, logged, or echoed (A05/A09).
        self._auth_token_env = auth_token_env
        self._auth_token_provider = auth_token_provider
        # Whether this provider understands `stream_options.include_usage`.
        # Every metered cloud provider on this adapter does, and for them the
        # field is the difference between a measured bill and a mystery. It is a
        # flag rather than an unconditional field because an endpoint that
        # rejects unknown keys would turn a metering improvement into an outage
        # on the local runtime, which is the one engine that costs nothing to
        # begin with.
        self._usage_stream_options = usage_stream_options
        self._timeout = httpx.Timeout(read_timeout_s, connect=connect_timeout_s)
        # ``transport`` is for test injection (httpx.MockTransport); None in
        # production. Documented here so the seam is explicit rather than
        # hidden behind a generic ``client_kwargs`` blob.
        self._transport = transport

    @property
    def base_url(self) -> str:
        # Intentionally NOT in error messages or logs — A05/A09.
        return self._base_url

    # ---- request body shaping (shared by execute + stream) ----

    @staticmethod
    def _build_openai_messages(request: ExecutionRequest) -> list[dict]:
        """Map ``ChatMessageOut`` history to the OpenAI wire shape.

        Text-only messages use the plain ``content: str`` shape. Messages that
        carry resolved image attachments (``image_urls`` — data URLs populated
        by the attachment resolver) use the OpenAI multimodal *content parts*
        shape so a vision-capable model actually sees the image::

            {"role": ..., "content": [
                {"type": "text", "text": "<the user's text>"},
                {"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}},
            ]}
        """
        out: list[dict] = []
        for m in request.messages:
            images = getattr(m, "image_urls", None) or []
            parts = getattr(m, "content_parts", None) or []
            if parts:
                if images:
                    raise ValueError("mixed inline and resolved image projections")
                wire = {"role": m.role, "content": [p.model_dump(exclude_none=True) for p in parts]}
                if m.tool_calls:
                    wire["tool_calls"] = [c.model_dump(exclude_none=True) for c in m.tool_calls]
                if m.tool_call_id:
                    wire["tool_call_id"] = m.tool_call_id
                out.append(wire)
                continue
            if m.role == "tool":
                if images or not m.tool_call_id or m.tool_calls:
                    raise ValueError("invalid tool result message")
                out.append(
                    {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content or ""}
                )
                continue
            if m.tool_calls:
                if m.role != "assistant" or images or m.tool_call_id:
                    raise ValueError("invalid assistant tool proposal message")
                out.append(
                    {
                        "role": "assistant",
                        "content": m.content,
                        "tool_calls": [call.model_dump(exclude_none=True) for call in m.tool_calls],
                    }
                )
                continue
            if m.tool_call_id:
                raise ValueError("tool call id requires a tool result")
            if not images:
                # Plain path — unchanged. File-only messages (content=None)
                # render as empty string.
                out.append({"role": m.role, "content": m.content or ""})
                continue
            parts: list[dict] = []
            if m.content:
                parts.append({"type": "text", "text": m.content})
            for url in images:
                parts.append({"type": "image_url", "image_url": {"url": url}})
            out.append({"role": m.role, "content": parts})
        return out

    @staticmethod
    def _log_payload_shape(messages: list[dict]) -> None:
        """Structural-only record of what actually goes on the wire (A09).

        The resolver can prove it injected content and still leave open whether
        that content survived to the request. This measures the assembled
        message list itself — counts and lengths, never the text — so
        "enrichment happened" and "the model received it" stop being the same
        claim.
        """
        text_chars = 0
        image_parts = 0
        for m in messages:
            content = m.get("content")
            if isinstance(content, str):
                text_chars += len(content)
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "image_url":
                        image_parts += 1
                    else:
                        text_chars += len(part.get("text") or "")
        log.warning(
            "attachment_diag stage=payload messages=%d text_chars=%d image_parts=%d",
            len(messages),
            text_chars,
            image_parts,
        )

    @staticmethod
    def _validate_tool_result(request: ExecutionRequest, calls: list[ToolCall]) -> None:
        # Model proposals remain untrusted even when the input catalog was
        # valid. Enforce client restrictions before any successful terminal.
        offered = {tool.function.name for tool in request.tools}
        choice = request.tool_choice
        kind = None
        if any(call.function.name not in offered for call in calls):
            kind = "unknown_tool_proposal"
        elif calls and choice == "none":
            kind = "unexpected_tool_calls"
        elif (choice == "required" or isinstance(choice, NamedToolChoice)) and not calls:
            kind = "required_tool_call_missing"
        elif isinstance(choice, NamedToolChoice) and any(
            call.function.name != choice.function.name for call in calls
        ):
            kind = "selected_tool_mismatch"
        elif request.parallel_tool_calls is False and len(calls) > 1:
            kind = "parallel_tool_calls_forbidden"
        if kind:
            raise ExecutorRuntimeError(provider=request.model_identity.provider,
                                       variant=request.model_identity.variant, kind=kind)

    @staticmethod
    def _validate_response_content(request: ExecutionRequest, content: str, calls: list[ToolCall]) -> None:
        response_format = request.response_format
        if response_format is None or response_format.type == "text" or (calls and not content):
            return  # A tool proposal is not a final structured-text answer.
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate JSON key")
                result[key] = value
            return result
        def reject_constant(value):
            raise ValueError("non-finite JSON constant")
        try:
            parsed = json.loads(content, object_pairs_hook=unique_object, parse_constant=reject_constant)
            if isinstance(response_format, JsonObjectFormat):
                if not isinstance(parsed, dict):
                    raise ValueError("JSON object required")
            else:
                # Explicit offline registry: validation cannot fetch a schema
                # from the network/filesystem or infer truth from formatting.
                Draft202012Validator(response_format.json_schema.schema_body,
                                     registry=Registry()).validate(parsed)
        except Exception:
            raise ExecutorRuntimeError(provider=request.model_identity.provider,
                                       variant=request.model_identity.variant,
                                       kind="structured_output_invalid") from None

    def _build_payload(self, request: ExecutionRequest, *, stream: bool) -> dict:
        from ..schemas import ImageContentPart
        needs_image = any(m.image_urls or any(isinstance(p, ImageContentPart) for p in m.content_parts)
                          for m in request.messages)
        if needs_image:
            try:
                engine = get_engine_registry().engine_for(request.model_identity.provider, request.model_identity.variant)
                image_capable = "image" in engine.capabilities.modalities
            except Exception:
                image_capable = False
            if not image_capable:
                raise ExecutorRuntimeError(provider=request.model_identity.provider,
                                           variant=request.model_identity.variant, kind="image_modality_unsupported")
        uses_tools = bool(request.tools) or any(
            message.role == "tool" or message.tool_calls for message in request.messages
        )
        if uses_tools:
            try:
                engine = get_engine_registry().engine_for(
                    request.model_identity.provider, request.model_identity.variant
                )
                tool_capable = engine.capabilities.tool_calling
                stream_capable = engine.capabilities.semantic_streaming
            except Exception:
                tool_capable = stream_capable = False
            if not tool_capable or (stream and not stream_capable):
                raise ExecutorRuntimeError(
                    provider=request.model_identity.provider,
                    variant=request.model_identity.variant,
                    kind="tool_capability_unavailable",
                )
        max_tokens = request.max_tokens
        if request.reasoning_effort != "none":
            # Give the visible answer room after the hidden reasoning phase,
            # which is drawn from the same budget (see module note above).
            max_tokens = max(max_tokens, _REASONING_MAX_TOKENS_FLOOR)
        messages = self._build_openai_messages(request)
        self._log_payload_shape(messages)
        payload: dict = {
            "model": request.model_identity.variant,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": request.reasoning_effort,
            "stream": stream,
        }
        if request.tools:
            payload["tools"] = [tool.model_dump(exclude_none=True) for tool in request.tools]
            if request.tool_choice is not None:
                payload["tool_choice"] = (
                    request.tool_choice.model_dump() if isinstance(request.tool_choice, NamedToolChoice)
                    else request.tool_choice
                )
        elif request.tool_choice not in (None, "none"):
            raise ValueError("tool_choice requires tools")
        if request.parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = request.parallel_tool_calls
        if request.response_format is not None:
            try:
                engine = get_engine_registry().engine_for(request.model_identity.provider, request.model_identity.variant)
                structured = engine.capabilities.structured_output
            except Exception:
                structured = False
            if request.response_format.type != "text" and not structured:
                raise ExecutorRuntimeError(provider=request.model_identity.provider,
                                           variant=request.model_identity.variant,
                                           kind="structured_output_unsupported")
            payload["response_format"] = request.response_format.model_dump(by_alias=True, exclude_none=True)
        if stream and self._usage_stream_options:
            # Without this an OpenAI-compatible provider streams no usage object
            # at all, so a streamed turn was structurally unmeasurable — which is
            # why the platform could not say what it had spent. The provider
            # answers with one final chunk carrying `usage` and an empty
            # `choices` list; `_parse_sse_line` is written to expect exactly that.
            payload["stream_options"] = {"include_usage": True}
        # Applied after the generic payload is built, so streaming and
        # non-streaming go through exactly one normalization path — a second
        # copy for stream() is how the two would drift.
        overrides = _PAYLOAD_OVERRIDES.get(
            (request.model_identity.provider, request.model_identity.variant)
        )
        if overrides:
            for key, value in overrides.items():
                if payload.get(key) != value:
                    log.warning(
                        "payload_normalized provider=%s model=%s field=%s requested=%r sent=%r",
                        request.model_identity.provider,
                        request.model_identity.variant,
                        key,
                        payload.get(key),
                        value,
                    )
                payload[key] = value
        return payload

    def _chat_path(self) -> str:
        """Chat-completions path, tolerant of a base URL that already ends /v1.

        Providers publish their base URL inconsistently: Ollama and Z.AI give a
        host/prefix without the version segment, while Moonshot documents
        ``https://api.moonshot.ai/v1``. Blindly appending ``/v1/chat/completions``
        produced ``/v1/v1/chat/completions`` and a 404 that looks like an
        auth/model problem rather than a URL problem.
        """
        if self._base_url.rstrip("/").endswith("/v1"):
            return "/chat/completions"
        return _OPENAI_COMPAT_PATH

    def _build_transport(self):
        return self._transport

    def _build_client(self, request: ExecutionRequest) -> httpx.AsyncClient:
        from app.security.outbound_url import pin_local_inference_url, UnsafeOutboundURLError
        try:
            target = pin_local_inference_url(self._base_url)
        except UnsafeOutboundURLError:
            raise ExecutorRuntimeError(provider=request.model_identity.provider,
                variant=request.model_identity.variant, kind="private_data_egress_denied") from None
        async def preserve_tls_identity(outbound):
            outbound.extensions["sni_hostname"] = target.sni_hostname
        kwargs: dict = {"timeout": self._timeout, "base_url": target.connect_url,
            "trust_env": False, "follow_redirects": False,
            "headers": {"Host": target.host_header},
            "event_hooks": {"request": [preserve_tls_identity]}}
        try:
            token = (
                self._auth_token_provider() if self._auth_token_provider is not None
                else os.environ.get(self._auth_token_env) if self._auth_token_env else None
            )
        except Exception:
            token = None
        if (self._auth_token_provider is not None or self._auth_token_env) and not token:
            raise ExecutorRuntimeError(
                provider=request.model_identity.provider,
                variant=request.model_identity.variant,
                kind="credential_unavailable",
            )
        if token:
            kwargs["headers"]["Authorization"] = f"Bearer {token}"
        transport = self._build_transport()
        if transport is not None:
            kwargs["transport"] = transport
        return httpx.AsyncClient(**kwargs)

    # ---- non-streaming ----

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """Run to completion and return the full result."""
        payload = self._build_payload(request, stream=False)
        try:
            async with self._build_client(request) as client:
                response = await client.post(self._chat_path(), json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            _log_provider_error(
                exc.response,
                request.model_identity.provider,
                request.model_identity.variant,
            )
            # A09: the body is LOGGED (sanitized, named fields only) but never
            # attached to the error that reaches the user surface.
            raise ExecutorRuntimeError(
                provider=request.model_identity.provider,
                variant=request.model_identity.variant,
                http_status=exc.response.status_code,
                kind="http_error",
            ) from None
        except (httpx.RequestError, ValueError):
            # Network failure or JSON decode failure. A09: no body.
            raise ExecutorRuntimeError(
                provider=request.model_identity.provider,
                variant=request.model_identity.variant,
                kind="transport_error",
            ) from None

        if request.usage is not None:
            outcome = request.usage.record_provider_usage(data.get("usage"))
            _log_usage_outcome(
                outcome,
                provider=request.model_identity.provider,
                variant=request.model_identity.variant,
                phase="execute",
            )

        choices = data.get("choices", [])
        if not choices:
            raise ExecutorRuntimeError(
                provider=request.model_identity.provider,
                variant=request.model_identity.variant,
                kind="empty_choices",
            )
        first = choices[0]
        message = first.get("message") or {}
        raw_tool_calls = message.get("tool_calls", [])
        if raw_tool_calls is None:
            raw_tool_calls = []
        if not isinstance(raw_tool_calls, list) or (
            raw_tool_calls and (not request.tools or request.tool_choice == "none")
        ):
            raise ExecutorRuntimeError(
                provider=request.model_identity.provider,
                variant=request.model_identity.variant,
                kind="unexpected_tool_calls",
            )
        try:
            tool_calls = [ToolCall.model_validate(call) for call in raw_tool_calls]
            if len({call.id for call in tool_calls}) != len(tool_calls) or any(
                not isinstance(json.loads(call.function.arguments), dict) for call in tool_calls
            ):
                raise ValueError("invalid tool calls")
        except ValueError:
            raise ExecutorRuntimeError(
                provider=request.model_identity.provider,
                variant=request.model_identity.variant,
                kind="malformed_tool_calls",
            ) from None
        content = message.get("content") or ""
        finish_reason = first.get("finish_reason") or "stop"
        self._validate_tool_result(request, tool_calls)
        self._validate_response_content(request, content, tool_calls)
        if tool_calls and finish_reason != "tool_calls":
            raise ExecutorRuntimeError(
                provider=request.model_identity.provider,
                variant=request.model_identity.variant,
                kind="inconsistent_tool_finish",
            )
        if finish_reason == "tool_calls" and not tool_calls:
            raise ExecutorRuntimeError(
                provider=request.model_identity.provider,
                variant=request.model_identity.variant,
                kind="missing_tool_calls",
            )
        return ExecutionResult(
            content=content,
            model_identity=request.model_identity,
            finish_reason=finish_reason,
            tool_calls=tool_calls,
        )

    # ---- streaming ----

    async def stream(self, request: ExecutionRequest) -> AsyncIterator[TokenFrame]:
        """Yield :class:`TokenFrame` frames as the model produces output."""
        payload = self._build_payload(request, stream=True)
        try:
            async with (
                self._build_client(request) as client,
                client.stream("POST", self._chat_path(), json=payload) as response,
            ):
                response.raise_for_status()
                # Track whether the model ever produced visible content. A
                # reasoning model can burn its whole token budget thinking and
                # finish with nothing to say; silently yielding an empty
                # answer is the worst outcome, because every layer reports
                # success while the user sees a blank bubble.
                saw_content = False
                structured_chunks: list[str] = []
                structured_size = 0
                saw_reasoning = False
                saw_tool_calls = False
                tool_parts: dict[int, dict[str, str]] = {}
                raw_tool_indexes: dict[int, int] = {}
                tool_ids: dict[str, int] = {}
                ambiguous_raw_indexes: set[int] = set()
                # The terminal frame is held back rather than yielded on sight.
                # In an OpenAI-compatible stream the usage chunk arrives AFTER
                # the finish_reason chunk, and the caller breaks its `async for`
                # the instant it sees done=True — which closes this generator
                # before the usage line is ever read. Draining first, then
                # yielding the terminal frame, makes "the caller saw done" imply
                # "usage has been recorded". The held frame carries no content,
                # so nothing the user reads is delayed.
                pending_done: TokenFrame | None = None
                async for line in response.aiter_lines():
                    try:
                        parsed = _parse_sse_line(line)
                    except ValueError:
                        raise ExecutorRuntimeError(
                            provider=request.model_identity.provider,
                            variant=request.model_identity.variant,
                            kind="malformed_tool_call_delta",
                        ) from None
                    if parsed.usage is not None and request.usage is not None:
                        outcome = request.usage.record_provider_usage(parsed.usage)
                        _log_usage_outcome(
                            outcome,
                            provider=request.model_identity.provider,
                            variant=request.model_identity.variant,
                            phase="stream",
                        )
                    frame = parsed.frame
                    if frame is None:
                        continue
                    if parsed.reasoning:
                        # The hidden chain-of-thought TEXT is not forwarded —
                        # the client renders delta verbatim — but the FRAME
                        # still is, with an empty delta. Dropping the frame
                        # entirely starved the client's state machine, so
                        # "thinking" never appeared. Suppress the text, keep
                        # the heartbeat.
                        saw_reasoning = True
                    if frame.delta:
                        saw_content = True
                        if request.response_format is not None:
                            structured_size += len(frame.delta)
                            if structured_size > MAX_EXECUTOR_OUTPUT_LENGTH:
                                raise ExecutorRuntimeError(provider=request.model_identity.provider,
                                                           variant=request.model_identity.variant,
                                                           kind="structured_output_too_long")
                            structured_chunks.append(frame.delta)
                    if frame.tool_call_deltas:
                        if not request.tools or request.tool_choice == "none":
                            raise ExecutorRuntimeError(
                                provider=request.model_identity.provider,
                                variant=request.model_identity.variant,
                                kind="unexpected_tool_calls",
                            )
                        saw_tool_calls = True
                        normalized_deltas = []
                        for delta in frame.tool_call_deltas:
                            if delta.id is None and delta.index in ambiguous_raw_indexes:
                                raise ExecutorRuntimeError(
                                    provider=request.model_identity.provider,
                                    variant=request.model_identity.variant,
                                    kind="ambiguous_tool_call_delta",
                                )
                            logical_index = raw_tool_indexes.get(delta.index, delta.index)
                            existing = tool_parts.get(logical_index)
                            if delta.id in tool_ids:
                                logical_index = tool_ids[delta.id]
                            elif delta.id and existing and existing["id"] not in ("", delta.id):
                                # Some Ollama-compatible streams reuse index 0 for
                                # successive calls. A new id starts a new proposal.
                                logical_index = max(tool_parts) + 1
                                ambiguous_raw_indexes.add(delta.index)
                            raw_tool_indexes[delta.index] = logical_index
                            normalized_deltas.append(
                                delta.model_copy(update={"index": logical_index})
                            )
                            part = tool_parts.setdefault(
                                logical_index, {"id": "", "name": "", "arguments": ""}
                            )
                            if delta.id:
                                part["id"] = delta.id
                                tool_ids[delta.id] = logical_index
                            if delta.function is not None:
                                if delta.function.name:
                                    if part["name"] and part["name"] != delta.function.name:
                                        raise ExecutorRuntimeError(
                                            provider=request.model_identity.provider,
                                            variant=request.model_identity.variant,
                                            kind="malformed_tool_call_delta",
                                        )
                                    part["name"] = delta.function.name
                                if delta.function.arguments is not None:
                                    if (
                                        len(part["arguments"]) + len(delta.function.arguments)
                                        > MAX_MESSAGE_CONTENT_LENGTH
                                    ):
                                        raise ExecutorRuntimeError(
                                            provider=request.model_identity.provider,
                                            variant=request.model_identity.variant,
                                            kind="tool_arguments_too_long",
                                        )
                                    part["arguments"] += delta.function.arguments
                        frame = frame.model_copy(update={"tool_call_deltas": normalized_deltas})
                    if frame.done:
                        # Keep the FIRST terminal frame: it carries the real
                        # finish_reason, where a trailing `[DONE]` only ever
                        # reports "stop".
                        if pending_done is None:
                            pending_done = frame
                        continue
                    yield frame
                if pending_done is not None:
                    calls = []
                    if request.tool_choice == "required" and not saw_tool_calls:
                        raise ExecutorRuntimeError(
                            provider=request.model_identity.provider,
                            variant=request.model_identity.variant,
                            kind="required_tool_call_missing",
                        )
                    if pending_done.finish_reason == "tool_calls" and not saw_tool_calls:
                        raise ExecutorRuntimeError(
                            provider=request.model_identity.provider,
                            variant=request.model_identity.variant,
                            kind="missing_tool_calls",
                        )
                    if saw_tool_calls:
                        if pending_done.finish_reason != "tool_calls" or sorted(tool_parts) != list(
                            range(len(tool_parts))
                        ):
                            raise ExecutorRuntimeError(
                                provider=request.model_identity.provider,
                                variant=request.model_identity.variant,
                                kind="malformed_tool_calls",
                            )
                        try:
                            calls = [
                                ToolCall.model_validate(
                                    {
                                        "id": part["id"],
                                        "type": "function",
                                        "function": {
                                            "name": part["name"],
                                            "arguments": part["arguments"],
                                        },
                                    }
                                )
                                for _, part in sorted(tool_parts.items())
                            ]
                            if len({call.id for call in calls}) != len(calls) or any(
                                not isinstance(json.loads(call.function.arguments), dict)
                                for call in calls
                            ):
                                raise ValueError("invalid tool calls")
                        except ValueError:
                            raise ExecutorRuntimeError(
                                provider=request.model_identity.provider,
                                variant=request.model_identity.variant,
                                kind="malformed_tool_calls",
                            ) from None
                    self._validate_tool_result(request, calls)
                    self._validate_response_content(request, "".join(structured_chunks), calls)
                    if not saw_content and not saw_tool_calls and saw_reasoning:
                        # Reasoning consumed everything. Fail loudly so the
                        # user gets a branded, actionable message instead
                        # of silence. Usage is already recorded above, so this
                        # expensive failure is billed AND accounted for.
                        raise ExecutorRuntimeError(
                            provider=request.model_identity.provider,
                            variant=request.model_identity.variant,
                            kind="reasoning_without_answer",
                        )
                    yield pending_done
                    return
                # EOF is not a provider terminal. Preserve partial output but
                # use the shared typed failure path so every consumer sees it.
                raise ExecutorRuntimeError(
                    provider=request.model_identity.provider,
                    variant=request.model_identity.variant,
                    kind="stream_incomplete",
                )
        except httpx.HTTPStatusError as exc:
            _log_provider_error(
                exc.response,
                request.model_identity.provider,
                request.model_identity.variant,
            )
            raise ExecutorRuntimeError(
                provider=request.model_identity.provider,
                variant=request.model_identity.variant,
                http_status=exc.response.status_code,
                kind="http_error",
            ) from None
        except httpx.RequestError:
            raise ExecutorRuntimeError(
                provider=request.model_identity.provider,
                variant=request.model_identity.variant,
                kind="transport_error",
            ) from None


def _log_usage_outcome(
    outcome: UsageRecordOutcome, *, provider: str, variant: str, phase: str
) -> None:
    """Surface a usage-integrity verdict with bounded, non-PII fields.

    Only the Registry identity (provider/variant), the phase and the verdict are
    emitted — never counts, never any part of the payload or the prompt, never a
    tenant/user id — so the label set stays low-cardinality (OWASP A09). An
    ACCEPTED measurement and an honest ABSENT are the expected paths and stay
    silent; a malformed or conflicting re-report is the anomaly worth an
    operator's eye and is logged at WARNING, an idempotent duplicate at DEBUG.
    Before this, every one of these outcomes was indistinguishable and silent.
    """
    if outcome in (UsageRecordOutcome.INVALID, UsageRecordOutcome.CONFLICT):
        log.warning(
            "usage_integrity provider=%s model=%s phase=%s outcome=%s",
            provider,
            variant,
            phase,
            outcome.value,
        )
    elif outcome is UsageRecordOutcome.DUPLICATE:
        log.debug(
            "usage_integrity provider=%s model=%s phase=%s outcome=%s",
            provider,
            variant,
            phase,
            outcome.value,
        )


def _log_provider_error(response: httpx.Response, provider: str, variant: str) -> None:
    """Log a provider rejection's type/message — never a credential.

    Until this existed, a 400 surfaced only as kind="http_error" with a status
    code, so the actual cause was invisible. Moonshot's
    "invalid temperature: only 0.6 is allowed for this model" cost a live
    debugging round precisely because the reason never reached a log.

    Only ``error.type`` / ``error.code`` / ``error.message`` are emitted. The
    request body (prompts, image data) and every header — including
    Authorization — are excluded by construction: this reads the RESPONSE only,
    and picks named fields rather than dumping the object.
    """
    detail_type = detail_msg = "unavailable"
    try:
        body = response.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            detail_type = str(err.get("type") or err.get("code") or "unknown")
            detail_msg = str(err.get("message") or "")[:300]
    except (ValueError, TypeError, AttributeError):
        # A malformed or non-JSON body must not mask the HTTP failure the caller
        # is already handling. The status still reaches the log below, which is
        # the part that matters, so this is recorded as a field rather than a
        # second log line for one event.
        detail_type = "unparsable_body"
    log.warning(
        "provider_error provider=%s model=%s status=%s error_type=%s message=%s",
        provider,
        variant,
        response.status_code,
        detail_type,
        detail_msg,
    )


class _Parsed(NamedTuple):
    """Internal result of parsing one SSE line.

    ``reasoning`` marks a chunk that carried ONLY hidden chain-of-thought.
    It is tracked separately from ``frame.delta`` because the public
    TokenFrame contract has no reasoning field and must not grow one: the
    browser renders ``delta`` verbatim, so surfacing reasoning there would
    leak the model's private scratchpad onto the user surface.

    ``usage`` is the provider's own token accounting. It rides alongside the
    frame rather than inside it for the same reason: :class:`TokenFrame` is
    serialised straight to the browser, and per-call cost accounting is an
    operator fact, not a user-surface one.
    """

    frame: TokenFrame | None
    reasoning: bool = False
    usage: dict | None = None


def _parse_sse_line(line: str) -> _Parsed:
    """Parse one SSE line into a :class:`TokenFrame` (plus reasoning marker).

    Returns an empty :class:`_Parsed` for blank lines, comments, and lines
    that don't carry a parsable ``data:`` payload — those are skipped.

    Reasoning models (kimi-k3, qwen3.5) stream their chain-of-thought in
    ``delta.reasoning_content`` and leave ``delta.content`` absent until the
    thinking phase ends. Verified against the live provider 2026-07-26:

        data: {"choices":[{"delta":{"reasoning_content":"The"}}]}

    Reading only ``content`` turned every one of those chunks into an empty
    delta, so the stream looked stalled and — if the token budget ran out
    during reasoning — the user received a completely blank answer while
    every layer reported success.
    """
    if not line:
        return _Parsed(None)
    if not line.startswith("data:"):
        return _Parsed(None)
    payload = line[len("data:") :].strip()
    if not payload:
        return _Parsed(None)
    if payload == "[DONE]":
        return _Parsed(TokenFrame(delta="", done=True, finish_reason="stop"))
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        # A09: do not log the line content (could include prompt fragments
        # echoed back by the server). Silent skip.
        return _Parsed(None)
    # Read usage BEFORE the choices check. With `stream_options.include_usage`
    # the provider closes the stream with a chunk that carries `usage` and an
    # EMPTY `choices` list — the exact shape the old early-return discarded, so
    # the one message that says what the call cost was the one being dropped.
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        usage = None
    choices = obj.get("choices") or []
    if not choices:
        return _Parsed(None, usage=usage)
    delta_obj = choices[0].get("delta") or {}
    content = delta_obj.get("content") or ""
    raw_tool_deltas = delta_obj.get("tool_calls", [])
    if not isinstance(raw_tool_deltas, list):
        raise ValueError("malformed tool call delta")
    finish_reason = choices[0].get("finish_reason")
    # Presence, not truthiness: a provider may send an empty reasoning string
    # as a keep-alive, which still means "still thinking", not "nothing".
    # A chunk that carries finish_reason is TERMINAL and must never be
    # classified as reasoning-only: the caller skips reasoning chunks, so
    # swallowing a terminal frame leaves the stream unterminated — no
    # assistant row, no visible answer, no error. That regressed production.
    is_reasoning = "reasoning_content" in delta_obj and not content and finish_reason is None
    done = finish_reason is not None
    return _Parsed(
        TokenFrame(
            delta=content,
            tool_call_deltas=raw_tool_deltas,
            done=done,
            finish_reason=finish_reason,
        ),
        reasoning=is_reasoning,
        usage=usage,
    )


__all__ = ["OpenAICompatExecutor"]
