"""Behavioral proof (SCALE-01 Option B) that the real streamed-turn path counts
completion tokens on the monotonic counter for every COMPLETED turn — single- or
multi-frame, including trailing provider usage — and never fabricates
completed-turn throughput on a cancelled or errored partial stream.

Drives the REAL ``_sse_token_stream_with_persistence`` with fakes (no DB): the
only module-level collaborators that touch a database (``_record_call_in_ledger``)
or emit the metric (``record_llm_turn``) are monkeypatched — the ledger to a no-op
and the metric to a capture. Throughput is derived downstream from
``rate(youtab_llm_tokens_total)``; there is no per-turn window to measure, so the
capture only asserts the counter inputs (completion_tokens) and TTFT, and that the
metric is NOT called on the non-completed paths.
"""

from __future__ import annotations

import types

import app.youtab_chat.endpoint as endpoint
import pytest
from app.youtab_chat.executors.protocol import (
    ExecutorRuntimeError,
    TokenFrame,
    UsageSnapshot,
)
from app.youtab_chat.governed_execution import GovernedExecution


class _SingleFrameExecutor:
    """Whole completion (content + done) in one frame; usage reported at done."""

    def __init__(self, usage: UsageSnapshot, tokens: int):
        self._usage = usage
        self._tokens = tokens

    async def stream(self, request):
        self._usage.completion_tokens = self._tokens
        self._usage.reported = True
        yield TokenFrame(delta="Hello world", done=True, finish_reason="stop")


class _MultiFrameTrailingUsageExecutor:
    """Several content frames, then a SEPARATE trailing frame carrying usage —
    i.e. the provider reports token counts only after its finish reason."""

    def __init__(self, usage: UsageSnapshot, tokens: int):
        self._usage = usage
        self._tokens = tokens

    async def stream(self, request):
        yield TokenFrame(delta="Hel")
        yield TokenFrame(delta="lo ")
        yield TokenFrame(delta="world")
        # The provider's trailing usage chunk is processed as the stream ends —
        # the executor finalizes the counts into the shared snapshot before the
        # terminal frame — so the finally reads real numbers, not an estimate.
        self._usage.completion_tokens = self._tokens
        self._usage.reported = True
        yield TokenFrame(delta="", done=True, finish_reason="stop")


class _DoneButUnreportedExecutor:
    """A completed turn where the provider reported no real usage (contract:
    the honesty gate suppresses emission, but record_llm_turn is still called)."""

    async def stream(self, request):
        yield TokenFrame(delta="hi", done=True, finish_reason="stop")


class _CancelledExecutor:
    """Content frames but NO done frame; the consumer disconnects mid-stream."""

    async def stream(self, request):
        yield TokenFrame(delta="partial ")
        yield TokenFrame(delta="answer")
        # never yields done; the generator is aclose()'d by the test


class _InternalErrorExecutor:
    """Raises a non-executor exception mid-stream (the internal-fault path)."""

    async def stream(self, request):
        yield TokenFrame(delta="partial")
        raise RuntimeError("boom")


class _ExecutorErrorExecutor:
    """Raises a provider ExecutorRuntimeError mid-stream (the provider-error path)."""

    async def stream(self, request):
        raise ExecutorRuntimeError(
            provider="acme_cloud", variant="model-x", http_status=503, kind="executor_error"
        )
        yield  # pragma: no cover - makes this an async generator


class _FakeRepo:
    async def persist_assistant_message(self, **kwargs):
        return None


class _FakeTurn:
    def note_engine_invoked(self):
        pass

    def close_if_open_sync(self, **kwargs):
        pass

    async def complete(self, *a, **k):
        pass

    async def fail(self, *a, **k):
        pass


def _identity():
    # Unknown provider/variant -> identity_is_local_runtime() returns False.
    return types.SimpleNamespace(provider="acme_cloud", variant="model-x")


def _make_stream(monkeypatch, executor, usage):
    captured: dict = {}

    def _capture(**kwargs):
        captured.update(kwargs)
        captured["_called"] = True

    monkeypatch.setattr(endpoint, "record_llm_turn", _capture)
    monkeypatch.setattr(endpoint, "_record_call_in_ledger", lambda **kw: None)

    identity = _identity()
    governed_call = GovernedExecution(
        executor=executor,
        request=types.SimpleNamespace(model_identity=identity, messages=[], usage=usage),
        session_factory=lambda: None,
        tenant_id="t1",
        actor_user_id="u1",
        thread_id="th1",
        usage_engine_id="acme_cloud.model-x",
        reservation_id=None,  # skips the DB-backed governance settle
    )
    gen = endpoint._sse_token_stream_with_persistence(
        governed_call=governed_call,
        repo_factory=_FakeRepo(),
        tenant_id="t1",
        thread_id="th1",
        model_identity=identity,
        sovereignty_class="cloud",
        actor_user_id="u1",
        turn=_FakeTurn(),
    )
    return gen, captured


async def _drain(gen):
    async for _frame in gen:
        pass


async def test_single_frame_completion_increments_the_token_counter(monkeypatch):
    usage = UsageSnapshot()
    gen, captured = _make_stream(monkeypatch, _SingleFrameExecutor(usage, tokens=11), usage)
    await _drain(gen)
    assert captured.get(
        "_called"
    ), "record_llm_turn was not called for a completed single-frame turn"
    assert captured["reported"] is True
    assert captured["completion_tokens"] == 11  # counted -> present in throughput telemetry
    assert captured["ttft_seconds"] is not None and captured["ttft_seconds"] >= 0
    assert "generation_seconds" not in captured  # Option B removed the per-turn window


async def test_multi_frame_completion_with_trailing_usage_is_counted(monkeypatch):
    usage = UsageSnapshot()
    gen, captured = _make_stream(
        monkeypatch, _MultiFrameTrailingUsageExecutor(usage, tokens=27), usage
    )
    await _drain(gen)
    assert captured.get(
        "_called"
    ), "record_llm_turn was not called for a completed multi-frame turn"
    assert captured["reported"] is True
    assert captured["completion_tokens"] == 27  # trailing-usage tokens counted
    assert captured["ttft_seconds"] is not None and captured["ttft_seconds"] >= 0


async def test_done_but_unreported_usage_still_calls_but_emits_nothing(monkeypatch):
    # Missing provider usage per the existing contract: the turn completed, so
    # record_llm_turn is invoked, but with reported=False the helper (unit-tested)
    # emits nothing. Here we assert the honesty bit is forwarded as False.
    usage = UsageSnapshot()  # default reported=False
    gen, captured = _make_stream(monkeypatch, _DoneButUnreportedExecutor(), usage)
    await _drain(gen)
    assert captured.get("_called") is True
    assert captured["reported"] is False


async def test_cancelled_partial_stream_does_not_count_throughput(monkeypatch):
    usage = UsageSnapshot()
    gen, captured = _make_stream(monkeypatch, _CancelledExecutor(), usage)
    # Consume the first delivered frame, then disconnect (close the generator).
    agen = gen.__aiter__()
    await agen.__anext__()
    await gen.aclose()  # -> GeneratorExit inside the stream; saw_done is False
    assert not captured.get("_called"), "a cancelled partial turn must not be counted"


async def test_internal_error_partial_stream_does_not_count_throughput(monkeypatch):
    usage = UsageSnapshot()
    gen, captured = _make_stream(monkeypatch, _InternalErrorExecutor(), usage)
    with pytest.raises(RuntimeError):
        await _drain(gen)
    assert not captured.get("_called"), "an errored partial turn must not be counted"


async def test_executor_runtime_error_does_not_count_throughput(monkeypatch):
    usage = UsageSnapshot()
    gen, captured = _make_stream(monkeypatch, _ExecutorErrorExecutor(), usage)
    # ExecutorRuntimeError is handled inside the stream (error frame + return),
    # so draining does not raise; the turn never reached done.
    await _drain(gen)
    assert not captured.get("_called"), "a provider-errored turn must not be counted"
