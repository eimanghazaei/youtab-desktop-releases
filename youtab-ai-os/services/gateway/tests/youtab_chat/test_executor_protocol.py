"""Capability 2 — IO shape + protocol contract tests."""

from __future__ import annotations

import inspect

import pytest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.youtab_chat.executors.protocol import (
    ExecutionRequest,
    ExecutionResult,
    ExecutorProtocol,
    ExecutorRuntimeError,
    TokenFrame,
    ToolCallDelta,
    ToolDefinition,
)
from app.youtab_chat.schemas import ChatMessageOut
from pydantic import ValidationError


def _ct_model_identity() -> ModelIdentity:
    return ModelIdentity(
        provider="ollama",
        family=ModelFamily.QWEN,
        variant="qwen2.5-coder:14b",
    )


def _ct_message(role: str = "user", content: str = "ct_text") -> ChatMessageOut:
    return ChatMessageOut(
        id=f"ct_msg_{role}",
        thread_id="ct_thread_1",
        sequence=0,
        role=role,  # type: ignore[arg-type]
        content=content,
    )


def test_ct_execution_request_constructs() -> None:
    req = ExecutionRequest(
        model_identity=_ct_model_identity(),
        messages=[_ct_message()],
    )
    assert req.schema_version == "1.0"
    assert req.temperature == 0.7
    # A tiny request receives the small dynamic default rather than reserving
    # the old universal 2048-token output budget.
    assert req.max_tokens == 512
    assert len(req.messages) == 1


def test_ct_execution_request_schema_version_locked() -> None:
    """OWASP A08: every wire payload pins schema_version='1.0'."""
    req = ExecutionRequest(
        model_identity=_ct_model_identity(),
        messages=[_ct_message()],
    )
    assert req.schema_version == "1.0"


def test_ct_execution_request_temperature_out_of_bounds_rejected() -> None:
    """OWASP A03: temperature bounded [0.0, 2.0]."""
    with pytest.raises(ValidationError):
        ExecutionRequest(
            model_identity=_ct_model_identity(),
            messages=[_ct_message()],
            temperature=3.5,
        )


def test_ct_execution_request_max_tokens_rejects_non_positive() -> None:
    """OWASP A03: max_tokens is bounded BELOW, at 1.

    This test used to assert an upper bound of 32,768 as well, and was the guard
    that kept it there. Owner mandate §7 removed the `le`: 32768 was a round
    number in a Pydantic field, not a property of any provider, and the real
    output limit is per-engine and belongs to the engine registry. Asserting a
    second, smaller, invented ceiling here meant an Owner who paid for a
    larger-output model could not use it.

    What remains is a shape rule, not a ceiling. Zero or negative output tokens
    is a malformed request — the model is being asked to say nothing — so `ge=1`
    stays and is what this test now pins.
    """
    for bad in (0, -1):
        with pytest.raises(ValidationError):
            ExecutionRequest(
                model_identity=_ct_model_identity(),
                messages=[_ct_message()],
                max_tokens=bad,
            )


def test_ct_execution_request_max_tokens_has_no_invented_upper_ceiling() -> None:
    """The positive half: a large output budget must be accepted, not clamped."""
    request = ExecutionRequest(
        model_identity=_ct_model_identity(),
        messages=[_ct_message()],
        max_tokens=999_999,
    )
    assert request.max_tokens == 999_999


def test_ct_execution_request_extra_field_rejected() -> None:
    """OWASP A03: extra='forbid' on the wire shape."""
    with pytest.raises(ValidationError):
        ExecutionRequest.model_validate(
            {
                "model_identity": _ct_model_identity().model_dump(),
                "messages": [_ct_message().model_dump()],
                "rogue_field": True,
            }
        )


def test_ct_execution_request_zero_messages_rejected() -> None:
    """Empty conversation history is not a valid input."""
    with pytest.raises(ValidationError):
        ExecutionRequest(model_identity=_ct_model_identity(), messages=[])


def test_ct_execution_request_carries_function_proposals_only() -> None:
    req = ExecutionRequest(
        model_identity=_ct_model_identity(),
        messages=[_ct_message()],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Find an item",
                    "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
                },
            }
        ],
        tool_choice="auto",
    )
    assert req.tools[0].function.name == "lookup"
    assert req.tools[0].function.parameters["type"] == "object"
    assert req.tool_choice == "auto"


def test_ct_tool_definition_rejects_unknown_or_non_function_shape() -> None:
    with pytest.raises(ValidationError):
        ToolDefinition.model_validate(
            {"type": "shell", "function": {"name": "run", "parameters": {}}}
        )
    with pytest.raises(ValidationError):
        ToolDefinition.model_validate(
            {"type": "function", "function": {"name": "run", "parameters": {}, "execute": True}}
        )


def test_ct_token_frame_default_construct() -> None:
    f = TokenFrame()
    assert f.schema_version == "1.0"
    assert f.delta == ""
    assert f.done is False
    assert f.finish_reason is None


def test_ct_token_frame_terminal() -> None:
    f = TokenFrame(delta="", done=True, finish_reason="stop")
    assert f.done is True
    assert f.finish_reason == "stop"


def test_ct_token_frame_schema_version_locked() -> None:
    """OWASP A08: every streamed frame pins schema_version='1.0'."""
    f = TokenFrame(delta="ct_tok")
    assert f.schema_version == "1.0"


def test_ct_stream_frame_preserves_indexed_partial_tool_proposals() -> None:
    frame = TokenFrame(
        tool_call_deltas=[
            ToolCallDelta(index=0, id="call_1", type="function", function={"name": "lookup"}),
            ToolCallDelta(index=0, function={"arguments": '{"key":'}),
        ]
    )
    assert frame.delta == ""
    assert frame.tool_call_deltas[0].id == "call_1"
    assert frame.tool_call_deltas[1].function.arguments == '{"key":'


def test_ct_tool_delta_rejects_unindexed_or_executable_fields() -> None:
    with pytest.raises(ValidationError):
        ToolCallDelta.model_validate({"function": {"arguments": "{}"}})
    with pytest.raises(ValidationError):
        ToolCallDelta.model_validate({"index": 0, "execute": True})


def test_ct_execution_result_round_trip() -> None:
    res = ExecutionResult(
        content="ct_reply",
        model_identity=_ct_model_identity(),
        finish_reason="stop",
    )
    assert res.schema_version == "1.0"
    assert res.content == "ct_reply"
    assert res.finish_reason == "stop"


def test_ct_execution_result_keeps_structured_tool_proposals() -> None:
    result = ExecutionResult(
        content="",
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"key":"value"}'},
            }
        ],
        model_identity=_ct_model_identity(),
        finish_reason="tool_calls",
    )
    assert result.tool_calls[0].function.arguments == '{"key":"value"}'
    assert result.model_dump()["tool_calls"][0]["id"] == "call_1"


def test_ct_executor_runtime_error_no_url_or_body_in_message() -> None:
    """OWASP A09: error message MUST NOT contain endpoint URL or body."""
    exc = ExecutorRuntimeError(
        provider="ollama",
        variant="qwen2.5-coder:14b",
        http_status=500,
    )
    msg = str(exc)
    assert "http://" not in msg
    assert "host.docker.internal" not in msg
    assert "ct_text" not in msg
    assert "ollama" in msg
    assert "500" in msg


def test_ct_executor_runtime_error_status_optional() -> None:
    exc = ExecutorRuntimeError(provider="ollama", variant="v1", kind="transport_error")
    assert exc.http_status is None
    assert "transport_error" in str(exc)


def test_ct_executor_protocol_declares_execute_and_stream() -> None:
    """The Protocol must declare both methods."""
    members = dict(inspect.getmembers(ExecutorProtocol))
    assert "execute" in members
    assert "stream" in members
