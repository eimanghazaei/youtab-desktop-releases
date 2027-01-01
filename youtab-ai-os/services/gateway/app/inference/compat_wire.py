"""OpenAI wire projection of the existing governed executor output.

This module translates protocol only. It neither dispatches tools nor owns
admission, execution, persistence, or usage settlement.
"""

from __future__ import annotations

import time
from typing import Any

from app.youtab_chat.executors.protocol import ExecutionResult, TokenFrame, UsageSnapshot


def _usage(usage: UsageSnapshot) -> dict[str, int] | None:
    # Estimated usage is retained by the governed ledger, not presented as
    # provider-reported wire usage.
    if not usage.reported:
        return None
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
    }


def completion_response(
    result: ExecutionResult,
    usage: UsageSnapshot,
    model: str,
    completion_id: str,
    *,
    created: int | None = None,
) -> dict[str, Any]:
    """Map one result without interpreting or executing tool proposals."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": None if result.tool_calls and not result.content else result.content,
    }
    if result.tool_calls:
        message["tool_calls"] = [call.model_dump(exclude_none=True) for call in result.tool_calls]
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": result.finish_reason,
            }
        ],
        "usage": _usage(usage),
    }


def stream_chunk(
    frame: TokenFrame,
    model: str,
    completion_id: str,
    *,
    first: bool = False,
    created: int | None = None,
) -> dict[str, Any]:
    """Map one executor frame, retaining indexed tool-call fragments."""
    delta: dict[str, Any] = {}
    if first:
        delta["role"] = "assistant"
    if frame.delta:
        delta["content"] = frame.delta
    if frame.tool_call_deltas:
        delta["tool_calls"] = [
            proposal.model_dump(exclude_none=True) for proposal in frame.tool_call_deltas
        ]
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": frame.finish_reason if frame.done else None,
            }
        ],
    }


def usage_chunk(
    usage: UsageSnapshot,
    model: str,
    completion_id: str,
    *,
    created: int | None = None,
) -> dict[str, Any] | None:
    """Return the optional final usage frame only for provider-reported counts."""
    reported = _usage(usage)
    if reported is None:
        return None
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": [],
        "usage": reported,
    }
