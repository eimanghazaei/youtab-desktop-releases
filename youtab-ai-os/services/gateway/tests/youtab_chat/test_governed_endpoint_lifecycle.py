"""The chat stream closes cognition before accounting and releases local slots."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from app.youtab_chat import endpoint, governed_execution
from app.youtab_chat.executors.protocol import TokenFrame, UsageSnapshot


def _stream_parts(frames: list[TokenFrame], events: list[str]):
    class Call:
        async def stream(self):
            for frame in frames:
                events.append("frame")
                yield frame

        def finish(self, **kwargs):
            events.append(f"finish:{kwargs['outcome']}")

    class Repo:
        async def persist_assistant_message(self, **kwargs):
            events.append("persist_assistant")

    class Turn:
        def note_engine_invoked(self):
            events.append("engine_invoked")

        async def complete(self, *_args, **_kwargs):
            events.append("brain_complete")

        async def fail(self, *_args, **_kwargs):
            events.append("brain_fail")

        def close_if_open_sync(self, **_kwargs):
            events.append("brain_close")

    return endpoint._sse_token_stream_with_persistence(
        governed_call=Call(),
        repo_factory=Repo(),
        tenant_id="tenant-1",
        thread_id="thread-1",
        model_identity=SimpleNamespace(provider="openai", variant="test-model"),
        sovereignty_class="cloud",
        actor_user_id="user-1",
        turn=Turn(),
    )


@pytest.mark.asyncio
async def test_terminal_stream_persists_and_closes_brain_before_accounting():
    events: list[str] = []
    stream = _stream_parts(
        [TokenFrame(delta="answer"), TokenFrame(done=True, finish_reason="stop")], events
    )
    async for _ in stream:
        pass

    assert events == [
        "engine_invoked",
        "frame",
        "frame",
        "persist_assistant",
        "brain_complete",
        "brain_close",
        "finish:answered",
    ]


@pytest.mark.asyncio
async def test_client_disconnect_finalizes_without_assistant_persistence():
    events: list[str] = []
    stream = _stream_parts(
        [TokenFrame(delta="partial"), TokenFrame(done=True, finish_reason="stop")], events
    )
    await anext(stream)
    await stream.aclose()

    assert events == ["engine_invoked", "frame", "brain_close", "finish:cancelled"]


@pytest.mark.asyncio
async def test_local_slot_released_once_when_stream_is_cancelled(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(governed_execution, "identity_is_local_runtime", lambda _: True)
    monkeypatch.setattr(
        governed_execution.runtime_availability,
        "enter_local_turn",
        lambda: events.append("enter"),
    )
    monkeypatch.setattr(
        governed_execution.runtime_availability,
        "leave_local_turn",
        lambda: events.append("leave"),
    )

    class Executor:
        async def stream(self, _request):
            events.append("stream")
            yield TokenFrame(delta="partial")
            yield TokenFrame(done=True, finish_reason="stop")

    call = governed_execution.GovernedExecution(
        executor=Executor(),
        request=SimpleNamespace(
            model_identity=SimpleNamespace(provider="ollama", variant="test-model"),
            messages=[],
            usage=UsageSnapshot(),
        ),
        session_factory=lambda: None,
        tenant_id="tenant-1",
        actor_user_id="user-1",
        thread_id="thread-1",
        usage_engine_id=None,
        reservation_id=None,
    )
    stream = call.stream()
    await anext(stream)
    await stream.aclose()
    call.finish(
        outcome="cancelled",
        output_text="partial",
        ledger_writer=lambda **_: events.append("ledger"),
    )
    call.finish(
        outcome="cancelled",
        output_text="partial",
        ledger_writer=lambda **_: events.append("ledger"),
    )

    assert events == ["enter", "stream", "leave", "ledger"]


@pytest.mark.asyncio
async def test_nonstream_executor_failure_is_accounted_and_settled_once(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(governed_execution, "identity_is_local_runtime", lambda _: False)
    monkeypatch.setattr(governed_execution, "settle_turn", lambda *a, **k: events.append("settle"))

    class Executor:
        async def execute(self, _request):
            events.append("execute")
            raise RuntimeError("provider stopped")

    call = governed_execution.GovernedExecution(
        executor=Executor(),
        request=SimpleNamespace(
            model_identity=SimpleNamespace(provider="openai", variant="test-model"),
            messages=[],
            usage=UsageSnapshot(),
        ),
        session_factory=lambda: None,
        tenant_id="tenant-1",
        actor_user_id="user-1",
        thread_id="thread-1",
        usage_engine_id="engine-1",
        reservation_id="reservation-1",
    )
    with pytest.raises(RuntimeError, match="provider stopped"):
        try:
            await call.execute()
        finally:
            call.finish(
                outcome="failed",
                output_text="",
                failure_kind="executor_error",
                ledger_writer=lambda **_: events.append("ledger"),
            )
    call.finish(
        outcome="failed",
        output_text="",
        failure_kind="executor_error",
        ledger_writer=lambda **_: events.append("ledger"),
    )

    assert events == ["execute", "ledger", "settle"]
