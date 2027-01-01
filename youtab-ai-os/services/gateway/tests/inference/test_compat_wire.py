"""The compatibility surface translates wire shapes without new authority."""

from __future__ import annotations

import pytest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.inference.compat_wire import completion_response, stream_chunk, usage_chunk
from app.inference.schemas import ChatCompletionsRequest, InferenceRequest
from app.youtab_chat.executors.protocol import (
    ExecutionResult,
    TokenFrame,
    ToolCallDelta,
    ToolCallFunctionDelta,
    UsageSnapshot,
)
from app.youtab_chat.schemas import ToolCall
from pydantic import ValidationError


def _identity() -> ModelIdentity:
    return ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant="test-model")


def _proposal() -> ToolCall:
    return ToolCall(
        id="call-1", type="function", function={"name": "lookup", "arguments": '{"key":"x"}'}
    )


def test_legacy_inference_request_remains_unchanged():
    request = InferenceRequest(message="hello")
    assert request.org_id == "org_youtab"
    assert request.user_id == "default"


def test_runtime_output_limit_spelling_maps_to_existing_executor_limit():
    request = ChatCompletionsRequest.model_validate(
        {
            "model": "engine-1",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 128,
        }
    )
    assert request.max_tokens == 128


def test_request_maps_tool_history_into_existing_message_and_tool_contracts():
    request = ChatCompletionsRequest.model_validate(
        {
            "model": "engine-1",
            "messages": [
                {"role": "user", "content": "look this up"},
                {"role": "assistant", "content": None, "tool_calls": [_proposal().model_dump()]},
                {"role": "tool", "tool_call_id": "call-1", "content": "result"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}},
                }
            ],
            "tool_choice": "auto",
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )
    messages = request.to_chat_messages()
    assert [message.role for message in messages] == ["user", "assistant", "tool"]
    assert messages[1].tool_calls[0].id == "call-1"
    assert messages[2].tool_call_id == "call-1"
    assert request.tools[0].function.name == "lookup"
    assert request.stream_options.include_usage is True


def _history_request(messages):
    return ChatCompletionsRequest.model_validate({"model": "engine-1", "messages": messages})


def _call_message(*ids):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {**_proposal().model_dump(), "id": call_id} for call_id in ids
        ],
    }


def _result_message(call_id):
    return {"role": "tool", "tool_call_id": call_id, "content": "untrusted result"}


@pytest.mark.parametrize(
    "tail",
    [
        [_result_message("call-1"), _result_message("call-1")],
        [],
        [{"role": "user", "content": "another request"}],
        [{"role": "assistant", "content": "premature answer"}],
        [{"role": "system", "content": "interrupt"}],
        [_result_message("wrong-id")],
        [_result_message("call-1"), {"role": "user", "content": "interrupt"}, _result_message("call-2")],
    ],
    ids=["duplicate-result", "unresolved-at-end", "user-interruption", "assistant-interruption", "system-interruption", "wrong-binding", "partial-parallel"],
)
def test_malformed_tool_exchange_is_rejected_at_request_boundary(tail):
    ids = ("call-1", "call-2") if len(tail) == 3 else ("call-1",)
    with pytest.raises(ValidationError):
        _history_request([_call_message(*ids), *tail])


@pytest.mark.parametrize("result_order", [("call-1", "call-2"), ("call-2", "call-1")])
def test_complete_parallel_results_preserve_order_and_original_history(result_order):
    history = [
        {"role": "system", "content": "Use approved capabilities"},
        {"role": "user", "content": "compare records"},
        _call_message("call-1", "call-2"),
        *[_result_message(call_id) for call_id in result_order],
        {"role": "assistant", "content": "comparison"},
        {"role": "user", "content": "next task"},
    ]
    request = _history_request(history)
    assert [m.tool_call_id for m in request.to_chat_messages()[3:5]] == list(result_order)
    assert history[2]["content"] is None
    assert [call["id"] for call in history[2]["tool_calls"]] == ["call-1", "call-2"]


def test_successive_complete_tool_exchanges_are_accepted():
    request = _history_request([
        _call_message("call-1"), _result_message("call-1"),
        _call_message("call-2"), _result_message("call-2"),
    ])
    assert [m.tool_call_id for m in request.to_chat_messages()] == [None, "call-1", None, "call-2"]


def test_developer_role_survives_existing_message_projection():
    request = _history_request([
        {"role": "system", "content": "Platform policy"},
        {"role": "developer", "content": "Use approved lookup only"},
        {"role": "user", "content": "Find the invoice"},
    ])
    projected = request.to_chat_messages()
    assert [m.role for m in projected] == ["system", "developer", "user"]
    assert projected[1].content == "Use approved lookup only"


@pytest.mark.parametrize("parallel", [False, True])
def test_named_choice_and_parallel_option_are_typed_and_preserved(parallel):
    choice = {"type": "function", "function": {"name": "lookup"}}
    request = ChatCompletionsRequest.model_validate({
        "model": "engine-1", "messages": [{"role": "user", "content": "find"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "tool_choice": choice, "parallel_tool_calls": parallel,
    })
    assert request.tool_choice.model_dump() == choice
    assert request.parallel_tool_calls is parallel


@pytest.mark.parametrize("bad", [
    {"tool_choice": {"type": "function", "function": {"name": "not-offered"}}},
    {"parallel_tool_calls": "false"},
    {"tool_choice": {"type": "function", "function": {"name": "lookup", "url": "http://untrusted"}}},
])
def test_tool_selection_does_not_admit_unoffered_or_malformed_options(bad):
    with pytest.raises(ValidationError):
        ChatCompletionsRequest.model_validate({"model": "engine-1", "messages": [{"role": "user", "content": "find"}], **bad})


@pytest.mark.parametrize(
    "payload",
    [
        {"model": "engine-1", "messages": [{"role": "unknown-role", "content": "x"}]},
        {"model": "engine-1", "messages": [{"role": "user", "content": "x"}], "unknown": 1},
        {
            "model": "engine-1",
            "messages": [{"role": "tool", "tool_call_id": "unknown", "content": "x"}],
        },
        {
            "model": "engine-1",
            "messages": [{"role": "user", "content": "x"}],
            "tool_choice": "required",
        },
        {
            "model": "engine-1",
            "messages": [{"role": "user", "content": "x"}],
            "stream_options": {"include_usage": True},
        },
        {
            "model": "engine-1",
            "messages": [{"role": "user", "content": "x"}],
            "stream": True,
            "stream_options": {"untrusted": True},
        },
        {
            "model": "engine-1",
            "messages": [{"role": "user", "content": "x"}],
            "stream": "yes",
        },
        {
            "model": "engine-1",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 64,
            "max_completion_tokens": 128,
        },
    ],
)
def test_unsupported_or_malformed_request_fails_closed(payload):
    with pytest.raises(ValidationError):
        ChatCompletionsRequest.model_validate(payload)


def test_nonstream_response_preserves_tool_proposals_finish_reason_and_reported_usage():
    usage = UsageSnapshot()
    usage.record_provider_usage({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})
    result = ExecutionResult(
        content="", tool_calls=[_proposal()], model_identity=_identity(), finish_reason="tool_calls"
    )
    wire = completion_response(result, usage, "engine-1", "completion-1", created=1)
    assert wire["choices"][0]["message"]["tool_calls"][0]["id"] == "call-1"
    assert wire["choices"][0]["message"]["content"] is None
    assert wire["choices"][0]["finish_reason"] == "tool_calls"
    assert wire["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def test_empty_text_response_does_not_become_tool_only_content():
    result = ExecutionResult(content="", model_identity=_identity(), finish_reason="stop")
    wire = completion_response(result, UsageSnapshot(), "engine-1", "completion-1", created=1)
    assert wire["choices"][0]["message"]["content"] == ""
    assert wire["usage"] is None


def test_stream_preserves_tool_deltas_and_reports_usage_only_if_measured():
    frame = TokenFrame(
        tool_call_deltas=[
            ToolCallDelta(
                index=0,
                id="call-1",
                type="function",
                function=ToolCallFunctionDelta(name="lookup", arguments='{"key":'),
            )
        ]
    )
    first = stream_chunk(frame, "engine-1", "completion-1", first=True, created=1)
    terminal = stream_chunk(
        TokenFrame(done=True, finish_reason="tool_calls"), "engine-1", "completion-1", created=1
    )
    assert first["choices"][0]["delta"]["role"] == "assistant"
    assert first["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == '{"key":'
    assert terminal["choices"][0]["finish_reason"] == "tool_calls"
    usage = UsageSnapshot()
    usage.record_estimate(prompt_tokens=3, completion_tokens=2)
    assert usage_chunk(usage, "engine-1", "completion-1") is None
    usage.record_provider_usage({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})
    assert usage_chunk(usage, "engine-1", "completion-1", created=1)["usage"]["total_tokens"] == 5
