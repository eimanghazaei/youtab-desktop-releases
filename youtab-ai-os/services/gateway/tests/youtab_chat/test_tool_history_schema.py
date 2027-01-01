"""Stateless model history keeps tool proposals and results together."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.youtab_chat import context_budget
from app.youtab_chat.context_budget import (
    budget_messages,
    estimate_message_tokens,
    estimate_tool_definition_tokens,
)
from app.youtab_chat.schemas import ChatMessageOut, ToolCall
from pydantic import ValidationError

IDENTITY = ModelIdentity(provider="moonshot", family=ModelFamily.GLM, variant="kimi-k3")


@pytest.fixture(autouse=True)
def _large_engine(monkeypatch):
    descriptor = SimpleNamespace(
        capabilities=SimpleNamespace(context_window=1_000_000, prompt_cache=False)
    )
    monkeypatch.setattr(context_budget, "_engine_descriptor", lambda _identity: descriptor)


def _message(sequence: int, role: str, content: str | None, **extra) -> ChatMessageOut:
    return ChatMessageOut(
        id=f"m-{sequence}",
        thread_id="stateless-request",
        sequence=sequence,
        role=role,
        content=content,
        **extra,
    )


def _call(arguments: str = '{"query":"x"}') -> ToolCall:
    return ToolCall.model_validate(
        {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": arguments}}
    )


def test_assistant_tool_proposal_and_result_preserve_wire_history() -> None:
    assistant = _message(1, "assistant", None, tool_calls=[_call()])
    result = _message(2, "tool", '{"found":true}', tool_call_id="call-1")
    assert assistant.model_dump()["tool_calls"][0]["function"]["arguments"] == '{"query":"x"}'
    assert result.model_dump()["tool_call_id"] == "call-1"
    assert [m.sequence for m in (assistant, result)] == [1, 2]


@pytest.mark.parametrize(
    "role,content,extra",
    [
        ("user", "prompt", {"tool_calls": [_call()]}),
        ("system", "policy", {"tool_call_id": "call-1"}),
        ("tool", "result", {}),
        ("tool", None, {"tool_call_id": "call-1"}),
        ("assistant", "text", {"tool_calls": [_call(), _call()]}),
    ],
)
def test_invalid_tool_history_message_shape_is_refused(role, content, extra) -> None:
    with pytest.raises(ValidationError):
        _message(1, role, content, **extra)


def test_tool_arguments_count_toward_context_budget() -> None:
    plain = _message(0, "assistant", None)
    proposed = _message(0, "assistant", None, tool_calls=[_call("x" * 800)])
    assert estimate_message_tokens(proposed) > estimate_message_tokens(plain) + 400


def test_tool_definition_schema_counts_against_model_context() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "x" * 600,
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }
    ]
    counted = estimate_tool_definition_tokens(tools)
    assert counted > 300
    selected = budget_messages(
        model_identity=IDENTITY,
        messages=[_message(0, "user", "current task")],
        reserved_output_tokens=512,
        reasoning_effort="none",
        active_context_tokens=2_000,
        tools=tools,
    )
    assert selected.report.tool_definition_tokens == counted
    assert [message.sequence for message in selected.messages] == [0]


def test_oversized_tool_definition_fails_before_model_dispatch() -> None:
    tools = [{"type": "function", "function": {"description": "x" * 2_000}}]
    with pytest.raises(ValueError, match="tool definitions exceed"):
        budget_messages(
            model_identity=IDENTITY,
            messages=[_message(0, "user", "current task")],
            reserved_output_tokens=512,
            reasoning_effort="none",
            active_context_tokens=2_000,
            tools=tools,
        )


def test_budget_keeps_complete_tool_exchange_in_original_order() -> None:
    history = [
        _message(0, "user", "find a record"),
        _message(1, "assistant", None, tool_calls=[_call()]),
        _message(2, "tool", "found", tool_call_id="call-1"),
    ]
    selected = budget_messages(
        model_identity=IDENTITY,
        messages=history,
        reserved_output_tokens=512,
        reasoning_effort="none",
    ).messages
    assert [message.sequence for message in selected] == [0, 1, 2]


def test_budget_drops_old_tool_exchange_as_one_unit() -> None:
    history = [
        _message(0, "user", "old task"),
        _message(1, "assistant", None, tool_calls=[_call("x" * 800)]),
        _message(2, "tool", "old result", tool_call_id="call-1"),
        _message(3, "user", "current task"),
    ]
    selected = budget_messages(
        model_identity=IDENTITY,
        messages=history,
        reserved_output_tokens=512,
        reasoning_effort="none",
        active_context_tokens=1_300,
    ).messages
    assert [message.sequence for message in selected] == [0, 3]


def test_latest_tool_exchange_fails_closed_if_it_cannot_fit() -> None:
    history = [
        _message(0, "user", "current task"),
        _message(1, "assistant", None, tool_calls=[_call("x" * 800)]),
        _message(2, "tool", "current result", tool_call_id="call-1"),
    ]
    with pytest.raises(ValueError, match="latest tool exchange"):
        budget_messages(
            model_identity=IDENTITY,
            messages=history,
            reserved_output_tokens=512,
            reasoning_effort="none",
            active_context_tokens=1_300,
        )


@pytest.mark.parametrize(
    "history",
    [
        [_message(0, "tool", "orphan", tool_call_id="call-1")],
        [_message(0, "assistant", None, tool_calls=[_call()])],
        [
            _message(0, "assistant", None, tool_calls=[_call()]),
            _message(1, "tool", "wrong", tool_call_id="call-2"),
        ],
    ],
)
def test_incomplete_or_mismatched_tool_history_is_refused(history) -> None:
    with pytest.raises(ValueError):
        budget_messages(
            model_identity=IDENTITY,
            messages=history,
            reserved_output_tokens=512,
            reasoning_effort="none",
        )
