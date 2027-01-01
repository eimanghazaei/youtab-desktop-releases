"""Tool proposals close the existing chat turn without granting effect authority.

The Layer-1 chat repository stores assistant text only. A tool-only proposal is
visible in the live stream but is not replayable from that repository yet.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from app.brain.contracts import FailureKind
from app.youtab_chat import endpoint
from app.youtab_chat.executors.protocol import TokenFrame, ToolCallDelta, ToolCallFunctionDelta


def _proposal(index: int, call_id: str) -> ToolCallDelta:
    return ToolCallDelta(
        index=index,
        id=call_id,
        type="function",
        function=ToolCallFunctionDelta(name="lookup", arguments='{"key":"value"}'),
    )


async def _run_terminal(frames: list[TokenFrame]):
    class GovernedCall:
        def __init__(self):
            self.finish = Mock()

        async def stream(self):
            for frame in frames:
                yield frame

    governed_call = GovernedCall()
    repo = SimpleNamespace(persist_assistant_message=AsyncMock())
    turn = SimpleNamespace(
        note_engine_invoked=Mock(),
        complete=AsyncMock(),
        fail=AsyncMock(),
        refuse=AsyncMock(),
        close_if_open_sync=Mock(),
    )
    identity = SimpleNamespace(provider="openai", variant="test-model")
    emitted = [
        chunk
        async for chunk in endpoint._sse_token_stream_with_persistence(
            governed_call=governed_call,
            repo_factory=repo,
            tenant_id="tenant-a",
            thread_id="thread-a",
            model_identity=identity,
            sovereignty_class="cloud",
            actor_user_id="user-a",
            turn=turn,
        )
    ]
    return repo, turn, governed_call.finish, emitted


@pytest.mark.asyncio
async def test_text_only_terminal_preserves_assistant_persistence():
    repo, turn, ledger, emitted = await _run_terminal(
        [TokenFrame(delta="answer"), TokenFrame(done=True, finish_reason="stop")],
    )
    repo.persist_assistant_message.assert_awaited_once()
    assert repo.persist_assistant_message.await_args.kwargs["content"] == "answer"
    turn.complete.assert_awaited_once_with("answer")
    turn.fail.assert_not_awaited()
    assert ledger.call_args.kwargs["outcome"] == "answered"
    assert json.loads(emitted[-1].removeprefix(b"data: "))["done"] is True


@pytest.mark.asyncio
async def test_tool_only_terminal_is_proposal_without_text_row_or_memory():
    repo, turn, ledger, emitted = await _run_terminal(
        [
            TokenFrame(tool_call_deltas=[_proposal(0, "call-1")]),
            TokenFrame(done=True, finish_reason="tool_calls"),
        ],
    )
    repo.persist_assistant_message.assert_not_awaited()
    turn.complete.assert_not_awaited()
    turn.fail.assert_not_awaited()
    turn.refuse.assert_awaited_once_with(FailureKind.TOOL_PROPOSAL_UNVERIFIED, "tool_proposal_not_verified")
    assert ledger.call_args.kwargs["outcome"] == "failed"
    assert ledger.call_args.kwargs["failure_kind"] == FailureKind.TOOL_PROPOSAL_UNVERIFIED.value
    assert any(b"call-1" in chunk for chunk in emitted)
    assert b"event: error" in emitted[-1]
    assert not any(b'"done":true' in chunk for chunk in emitted)


@pytest.mark.asyncio
async def test_text_with_tool_proposal_is_not_promoted_to_task_success():
    repo, turn, ledger, _ = await _run_terminal(
        [
            TokenFrame(delta="I can check that.", tool_call_deltas=[_proposal(0, "call-1")]),
            TokenFrame(done=True, finish_reason="tool_calls"),
        ],
    )
    repo.persist_assistant_message.assert_not_awaited()
    turn.complete.assert_not_awaited()
    turn.refuse.assert_awaited_once_with(FailureKind.TOOL_PROPOSAL_UNVERIFIED, "tool_proposal_not_verified")
    assert ledger.call_args.kwargs["outcome"] == "failed"


@pytest.mark.asyncio
async def test_multiple_tool_proposals_remain_visible_and_unexecuted():
    repo, turn, _, emitted = await _run_terminal(
        [
            TokenFrame(tool_call_deltas=[_proposal(0, "call-1"), _proposal(1, "call-2")]),
            TokenFrame(done=True, finish_reason="tool_calls"),
        ],
    )
    streamed = [json.loads(chunk.removeprefix(b"data: ").strip())
                for chunk in emitted if chunk.startswith(b"data: ")]
    assert [call["id"] for call in streamed[0]["tool_call_deltas"]] == ["call-1", "call-2"]
    repo.persist_assistant_message.assert_not_awaited()
    turn.complete.assert_not_awaited()
    turn.refuse.assert_awaited_once_with(FailureKind.TOOL_PROPOSAL_UNVERIFIED, "tool_proposal_not_verified")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frames",
    [
        [TokenFrame(done=True, finish_reason="tool_calls")],
        [TokenFrame(tool_call_deltas=[_proposal(0, "call-1")])],
        [
            TokenFrame(tool_call_deltas=[_proposal(0, "call-1")]),
            TokenFrame(done=True, finish_reason="stop"),
        ],
    ],
)
async def test_missing_or_inconsistent_tool_terminal_fails_closed(frames):
    repo, turn, ledger, emitted = await _run_terminal(frames)
    repo.persist_assistant_message.assert_not_awaited()
    turn.complete.assert_not_awaited()
    turn.fail.assert_awaited_once()
    assert ledger.call_args.kwargs["outcome"] == "empty"
    assert b"event: error" in emitted[-1]
    assert not any(b'"done":true' in chunk for chunk in emitted)


@pytest.mark.asyncio
async def test_done_is_withheld_until_assistant_persistence_and_brain_closure():
    repo, turn, _, emitted = await _run_terminal([
        TokenFrame(delta="answer", done=True, finish_reason="stop"),
    ])
    repo.persist_assistant_message.assert_awaited_once()
    turn.complete.assert_awaited_once_with("answer")
    assert len(emitted) == 1
    assert json.loads(emitted[0].removeprefix(b"data: "))["done"] is True


@pytest.mark.asyncio
async def test_persistence_failure_cannot_send_success_terminal():
    class GovernedCall:
        def finish(self, **_kwargs):
            pass

        async def stream(self):
            yield TokenFrame(delta="candidate")
            yield TokenFrame(done=True, finish_reason="stop")

    repo = SimpleNamespace(persist_assistant_message=AsyncMock(side_effect=RuntimeError("db down")))
    turn = SimpleNamespace(note_engine_invoked=Mock(), complete=AsyncMock(),
                           fail=AsyncMock(), refuse=AsyncMock(), close_if_open_sync=Mock())
    emitted = []
    with pytest.raises(RuntimeError, match="db down"):
        async for chunk in endpoint._sse_token_stream_with_persistence(
            governed_call=GovernedCall(), repo_factory=repo,
            tenant_id="tenant-a", thread_id="thread-a",
            model_identity=SimpleNamespace(provider="openai", variant="test-model"),
            sovereignty_class="cloud", actor_user_id="user-a", turn=turn,
        ):
            emitted.append(chunk)
    assert len(emitted) == 1
    assert not any(b'"done":true' in chunk for chunk in emitted)
    turn.complete.assert_not_awaited()


# ---------------------------------------------------------------------------
# A delegated run that outlives the turn is handed to the client as its OWN SSE
# event, on the same rule the activity and artifact channels follow: it is a
# handle, not an answer, so it must reach the browser and must NOT reach the
# stored transcript. Pinned at the wire because the executor-level tests can
# only show the frame was produced, not that it was named and routed correctly.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pending_run_is_emitted_as_its_own_event_and_never_persisted():
    repo, _turn, _ledger, emitted = await _run_terminal(
        [
            TokenFrame(delta="This is taking longer than one chat turn."),
            TokenFrame(
                pending_run={"schema_version": "1.0", "run_id": "run_x", "status": "running"}
            ),
            TokenFrame(done=True, finish_reason="stop"),
        ],
    )
    wire = b"".join(emitted).decode("utf-8")
    assert (
        "event: delegation_pending" in wire
    ), "the handle never reached the wire; the client cannot follow the run"
    payload = json.loads(
        next(
            line.removeprefix("data: ")
            for line in wire.splitlines()
            if line.startswith("data: ") and "run_x" in line
        )
    )
    assert payload == {"schema_version": "1.0", "run_id": "run_x", "status": "running"}

    stored = repo.persist_assistant_message.await_args.kwargs["content"]
    assert "run_x" not in stored, "an internal run id must not be written into the transcript"
    assert stored == "This is taking longer than one chat turn."
