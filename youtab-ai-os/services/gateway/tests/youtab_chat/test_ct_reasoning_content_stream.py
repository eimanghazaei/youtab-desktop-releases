"""Contract tests — reasoning-model streams must not produce blank answers.

Verified against the live provider 2026-07-26: kimi-k3 streams its hidden
chain-of-thought as ``delta.reasoning_content`` and leaves ``delta.content``
absent until the thinking phase ends:

    data: {"choices":[{"delta":{"reasoning_content":"The"}}]}

The parser previously read only ``content``, so every such chunk became an
empty delta. Two consequences, both of which look like success at every layer:

  * the stream appears stalled while the model thinks;
  * if the token budget runs out during reasoning, the user gets a completely
    blank reply and the logs show HTTP 200.

These tests pin both, and pin that hidden reasoning never reaches the client.
"""

from __future__ import annotations

import pytest
from app.youtab_chat.executors.openai_compat import _parse_sse_line


def _line(delta: dict, finish=None) -> str:
    import json

    return "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]})


def test_ct_reasoning_chunk_is_flagged_and_carries_no_delta():
    parsed = _parse_sse_line(_line({"reasoning_content": "The user"}))
    assert parsed.reasoning is True
    assert parsed.frame is not None
    assert parsed.frame.delta == "", "hidden reasoning must never become visible delta"


def test_ct_content_chunk_is_not_flagged_as_reasoning():
    parsed = _parse_sse_line(_line({"content": "Hello"}))
    assert parsed.reasoning is False
    assert parsed.frame.delta == "Hello"


def test_ct_empty_reasoning_string_still_counts_as_thinking():
    """Presence, not truthiness — an empty keep-alive still means 'thinking'."""
    parsed = _parse_sse_line(_line({"reasoning_content": ""}))
    assert parsed.reasoning is True


def test_ct_chunk_with_both_prefers_visible_content():
    parsed = _parse_sse_line(_line({"reasoning_content": "hmm", "content": "Answer"}))
    assert parsed.reasoning is False
    assert parsed.frame.delta == "Answer"


def test_ct_done_marker_still_parses():
    parsed = _parse_sse_line("data: [DONE]")
    assert parsed.frame.done is True
    assert parsed.reasoning is False


def test_ct_unparsable_and_blank_lines_are_skipped():
    for bad in ("", "event: ping", "data: {not json", "data:"):
        assert _parse_sse_line(bad).frame is None


@pytest.mark.parametrize(
    "delta,expect_reasoning",
    [
        ({"reasoning_content": "x"}, True),
        ({"content": "x"}, False),
        ({}, False),
    ],
)
def test_ct_reasoning_detection_matrix(delta, expect_reasoning):
    assert _parse_sse_line(_line(delta)).reasoning is expect_reasoning


# ---------------------------------------------------------------------------
# End-to-end stream behaviour
# ---------------------------------------------------------------------------


def _run_stream(lines):
    """Drive OpenAICompatExecutor.stream() over a canned SSE body."""
    import asyncio

    import httpx
    from app.cognitive.model_router.models import ModelFamily, ModelIdentity
    from app.youtab_chat.executors.openai_compat import OpenAICompatExecutor
    from app.youtab_chat.executors.protocol import ExecutionRequest
    from app.youtab_chat.schemas import ChatMessageOut

    body = "".join(f"{ln}\n\n" for ln in lines).encode()
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
    )
    ex = OpenAICompatExecutor(base_url="http://test", transport=transport)
    req = ExecutionRequest(
        model_identity=ModelIdentity(
            provider="moonshot", family=ModelFamily.GLM, variant="kimi-k3"
        ),
        messages=[ChatMessageOut(id="m1", thread_id="t1", sequence=1, role="user", content="hi")],
    )

    async def _go():
        return [f async for f in ex.stream(req)]

    return asyncio.run(_go())


def test_ct_reasoning_then_content_yields_only_the_answer():
    """The kimi-k3 shape: think first, answer second."""
    frames = _run_stream(
        [
            _line({"reasoning_content": "The"}),
            _line({"reasoning_content": " user"}),
            _line({"content": "STREAM_OK"}),
            _line({}, finish="stop"),
        ]
    )
    deltas = [f.delta for f in frames]
    assert "STREAM_OK" in deltas, "the visible answer must survive"
    assert all(d != "The" and d != " user" for d in deltas), "reasoning leaked to the client"
    assert frames[-1].done is True


def test_ct_reasoning_only_stream_raises_instead_of_returning_blank():
    """Budget exhausted during thinking -> a branded error, never silence."""
    from app.youtab_chat.executors.protocol import ExecutorRuntimeError

    with pytest.raises(ExecutorRuntimeError) as err:
        _run_stream(
            [
                _line({"reasoning_content": "thinking"}),
                _line({}, finish="length"),
            ]
        )
    assert err.value.kind == "reasoning_without_answer"


def test_ct_reasoning_without_answer_has_a_branded_user_message():
    """The new failure kind must not fall through to the generic sentence."""
    from app.core.brand_lint import find_brand_leaks
    from app.youtab_chat.endpoint import _branded_executor_error_detail
    from app.youtab_chat.executors.protocol import ExecutorRuntimeError

    detail = _branded_executor_error_detail(
        ExecutorRuntimeError(
            provider="moonshot", variant="kimi-k3", kind="reasoning_without_answer"
        )
    )
    assert find_brand_leaks(detail) == []
    assert "thinking budget" in detail


# ---------------------------------------------------------------------------
# Production regression, 2026-07-26: Chat returned nothing at all.
# ---------------------------------------------------------------------------


def test_ct_terminal_chunk_is_never_classified_as_reasoning():
    """The exact production break.

    A chunk can carry BOTH reasoning_content and finish_reason. Classifying it
    as reasoning-only made the caller skip it, so the terminal frame was
    swallowed: the stream never ended, no assistant row was written, and the
    user saw neither a thinking state nor an answer nor an error.
    """
    parsed = _parse_sse_line(_line({"reasoning_content": "done thinking"}, finish="stop"))
    assert parsed.reasoning is False, "a terminal chunk must never be skippable"
    assert parsed.frame.done is True


def test_ct_reasoning_chunks_still_yield_a_frame():
    """Suppress the reasoning TEXT, never the frame.

    Dropping reasoning frames entirely starved the client's state machine, so
    "thinking" never rendered. The frame is the heartbeat; only its text is
    private.
    """
    frames = _run_stream(
        [
            _line({"reasoning_content": "The"}),
            _line({"reasoning_content": " user"}),
            _line({"content": "ANSWER"}),
            _line({}, finish="stop"),
        ]
    )
    assert len(frames) >= 4, "reasoning frames must reach the client as heartbeats"
    assert [f.delta for f in frames].count("") >= 2, "reasoning text must be stripped"
    assert "ANSWER" in [f.delta for f in frames]
    assert frames[-1].done is True


def test_ct_stream_terminates_when_finish_arrives_on_a_reasoning_chunk():
    """End-to-end: the stream must complete, not hang."""
    frames = _run_stream(
        [
            _line({"content": "hi"}),
            _line({"reasoning_content": "wrapping up"}, finish="stop"),
        ]
    )
    assert frames[-1].done is True, "the stream must terminate"
    assert any(f.delta == "hi" for f in frames)
