"""Compatibility inference uses the existing governed call lifecycle."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from app.cognitive.model_router.models import ModelFamily, ModelIdentity
from app.inference import service
from app.inference.schemas import ChatCompletionsRequest
from app.youtab_chat.executors.protocol import (
    ExecutionResult,
    ExecutorRuntimeError,
    TokenFrame,
    UsageSnapshot,
)
from app.youtab_chat.schemas import ToolCall
from fastapi import HTTPException


def _identity() -> ModelIdentity:
    return ModelIdentity(provider="ollama", family=ModelFamily.QWEN, variant="qwen2.5-coder:14b")


def _request(*, stream: bool = False) -> ChatCompletionsRequest:
    return ChatCompletionsRequest(
        model="ollama.engine",
        messages=[{"role": "user", "content": "hello"}],
        stream=stream,
    )


class _Call:
    def __init__(self, *, result=None, frames=None, error=None):
        self.usage = UsageSnapshot()
        self.result = result
        self.frames = frames or []
        self.error = error
        self.finishes = []
        self.stream_closed = False

    async def execute(self):
        if self.error:
            raise self.error
        return self.result

    async def stream(self):
        try:
            for frame in self.frames:
                yield frame
            if self.error:
                raise self.error
        finally:
            self.stream_closed = True

    def finish(self, **kwargs):
        if not self.finishes:
            self.finishes.append(kwargs)


def _admit(monkeypatch, call: _Call):
    monkeypatch.setattr(
        service, "inference_binding_for_engine", lambda _: ("ollama.engine", "eco.v01")
    )
    prepared = []

    def prepare(**kwargs):
        prepared.append(kwargs)
        return call

    monkeypatch.setattr(service.GovernedExecution, "prepare", prepare)
    return prepared


@pytest.mark.asyncio
async def test_failed_dispatch_journal_releases_unused_reservation(monkeypatch):
    releases = []
    call = _Call()
    call.release_before_send = lambda *, reason: releases.append(reason)
    _admit(monkeypatch, call)

    def reject():
        raise RuntimeError("journal unavailable")

    with pytest.raises(RuntimeError, match="journal unavailable"):
        await service.execute_compatible_inference(
            _request(), tenant_id="tenant", user_id="user", model_identity=_identity(),
            executor=SimpleNamespace(), before_dispatch=reject,
        )
    assert releases == ["dispatch_journal_failed"]
    assert call.finishes == []


@pytest.mark.asyncio
async def test_nonstream_uses_shared_kernel_and_finishes_tool_only_proposal(monkeypatch):
    identity = _identity()
    tool = ToolCall(id="call-1", function={"name": "lookup", "arguments": '{"id":1}'})
    call = _Call(
        result=ExecutionResult(
            content="", tool_calls=[tool], model_identity=identity, finish_reason="tool_calls"
        )
    )
    prepared = _admit(monkeypatch, call)
    result, usage = await service.execute_compatible_inference(
        _request(),
        tenant_id="tenant-1",
        user_id="user-1",
        model_identity=identity,
        executor=SimpleNamespace(),
    )
    assert result.tool_calls == [tool]
    assert usage is call.usage
    assert len(prepared) == 1
    assert prepared[0]["thread_id"] is None
    assert prepared[0]["tenant_id"] == "tenant-1"
    assert prepared[0]["actor_user_id"] == "user-1"
    assert call.finishes == [
        {
            "outcome": "answered",
            "output_text": '{"id":1}',
            "completed": True,
            "http_status": None,
            "failure_kind": None,
        }
    ]


@pytest.mark.asyncio
async def test_nonstream_executor_failure_finishes_once(monkeypatch):
    call = _Call(error=ExecutorRuntimeError(provider="ollama", variant="qwen", kind="timeout"))
    _admit(monkeypatch, call)
    with pytest.raises(ExecutorRuntimeError):
        await service.execute_compatible_inference(
            _request(),
            tenant_id="tenant-1",
            user_id="user-1",
            model_identity=_identity(),
            executor=SimpleNamespace(),
        )
    assert len(call.finishes) == 1
    assert call.finishes[0]["outcome"] == "failed"
    assert call.finishes[0]["failure_kind"] == "timeout"


@pytest.mark.asyncio
async def test_nonstream_empty_without_tool_proposal_fails_closed(monkeypatch):
    identity = _identity()
    call = _Call(result=ExecutionResult(content="", model_identity=identity, finish_reason="stop"))
    _admit(monkeypatch, call)
    with pytest.raises(ExecutorRuntimeError, match="empty_response"):
        await service.execute_compatible_inference(
            _request(),
            tenant_id="tenant-1",
            user_id="user-1",
            model_identity=identity,
            executor=SimpleNamespace(),
        )
    assert len(call.finishes) == 1
    assert call.finishes[0]["outcome"] == "empty"
    assert call.finishes[0]["failure_kind"] == "empty_response"
    assert call.finishes[0]["completed"] is False


@pytest.mark.asyncio
async def test_stream_prepares_before_headers_and_settles_on_terminal(monkeypatch):
    call = _Call(frames=[TokenFrame(delta="answer"), TokenFrame(done=True, finish_reason="stop")])
    prepared = _admit(monkeypatch, call)
    frames, usage, close_stream = await service.start_compatible_stream(
        _request(stream=True),
        tenant_id="tenant-1",
        user_id="user-1",
        model_identity=_identity(),
        executor=SimpleNamespace(),
    )
    assert len(prepared) == 1
    assert prepared[0]["require_stream_capability"] is True
    assert call.finishes == []
    got = [frame async for frame in frames]
    assert [frame.done for frame, _ in got] == [False, True]
    assert all(snapshot is usage for _, snapshot in got)
    assert len(call.finishes) == 1
    assert call.finishes[0]["outcome"] == "answered"
    assert call.finishes[0]["output_text"] == "answer"
    await close_stream()
    assert len(call.finishes) == 1


@pytest.mark.asyncio
async def test_stream_disconnect_finishes_once(monkeypatch):
    call = _Call(frames=[TokenFrame(delta="partial"), TokenFrame(done=True)])
    _admit(monkeypatch, call)
    frames, _, close_stream = await service.start_compatible_stream(
        _request(stream=True),
        tenant_id="tenant-1",
        user_id="user-1",
        model_identity=_identity(),
        executor=SimpleNamespace(),
    )
    await anext(frames)
    await close_stream()
    assert len(call.finishes) == 1
    assert call.finishes[0]["outcome"] == "cancelled"
    assert call.finishes[0]["output_text"] == "partial"
    assert call.stream_closed is True


@pytest.mark.asyncio
async def test_stream_cleanup_before_first_frame_settles_reserved_call(monkeypatch):
    call = _Call(frames=[TokenFrame(delta="never reached")])
    _admit(monkeypatch, call)
    frames, _, close_stream = await service.start_compatible_stream(
        _request(stream=True),
        tenant_id="tenant-1",
        user_id="user-1",
        model_identity=_identity(),
        executor=SimpleNamespace(),
    )
    await close_stream()
    await frames.aclose()
    assert len(call.finishes) == 1
    assert call.finishes[0]["outcome"] == "cancelled"
    assert call.finishes[0]["failure_kind"] == "stream_not_started"
    assert call.stream_closed is False


@pytest.mark.asyncio
async def test_stream_empty_terminal_is_not_emitted_as_success(monkeypatch):
    call = _Call(frames=[TokenFrame(done=True, finish_reason="stop")])
    _admit(monkeypatch, call)
    frames, _, close_stream = await service.start_compatible_stream(
        _request(stream=True),
        tenant_id="tenant-1",
        user_id="user-1",
        model_identity=_identity(),
        executor=SimpleNamespace(),
    )
    with pytest.raises(ExecutorRuntimeError, match="empty_response"):
        _ = [frame async for frame in frames]
    await close_stream()
    assert len(call.finishes) == 1
    assert call.finishes[0]["outcome"] == "empty"
    assert call.finishes[0]["failure_kind"] == "empty_response"
    assert call.finishes[0]["completed"] is False


def test_unmetered_model_fails_before_prepare(monkeypatch):
    call = _Call()
    prepared = _admit(monkeypatch, call)
    monkeypatch.setattr(service, "inference_binding_for_engine", lambda _: None)
    with pytest.raises(HTTPException) as error:
        service._prepare_compatible_call(
            _request(),
            tenant_id="tenant-1",
            user_id="user-1",
            model_identity=_identity(),
            executor=SimpleNamespace(),
            streaming=False,
        )
    assert error.value.status_code == 503
    assert prepared == []
