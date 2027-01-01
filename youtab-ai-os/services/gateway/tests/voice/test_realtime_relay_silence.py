"""Regression: the OpenAI realtime relay must end a silent call.

The relay has no natural end: the OpenAI session stays open until someone
closes it, and the ``end_call`` function tool was reverted at ``d83774a``.
A call whose conversation finished (goodbye said, nobody talking) used to
hang forever — the forwarders kept waiting on their sockets and nothing
ever returned from ``run()``, so the bridge never saw the engine finish
and Twilio never hung the call up.

``_silence_watcher`` closes the relay when no audio has flowed in either
direction for ``REALTIME_MAX_SILENCE_SECONDS`` (default 30s). These tests
drive it directly with a tiny silence window so they run fast and need no
OpenAI connection.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock

import pytest
from app.voice.streaming.base import AudioChunk, StreamSession
from app.voice.streaming.realtime_relay import OpenAIRealtimeEngine


def _session(stream_sid: str | None = "SM-test") -> StreamSession:
    return StreamSession(
        call_id="c-1",
        tenant_id="t",
        user_id="u",
        language="en-US",
        voice_id="ignored-by-realtime",
        stream_sid=stream_sid,
    )


def _engine(*, max_silence_seconds: float) -> OpenAIRealtimeEngine:
    engine = OpenAIRealtimeEngine(session=_session(), websocket=MagicMock())
    engine._max_silence_seconds = max_silence_seconds
    return engine


@pytest.mark.asyncio
async def test_silence_watcher_returns_when_nothing_has_been_said():
    """No audio in either direction for the window → watcher returns, which
    makes ``run()`` tear the session down and the bridge hang up."""
    engine = _engine(max_silence_seconds=0.1)
    engine._last_audio_at = time.monotonic() - 5.0
    await asyncio.wait_for(engine._silence_watcher(), timeout=3.0)


@pytest.mark.asyncio
async def test_silence_watcher_does_not_return_while_audio_flows():
    """Fresh audio resets the clock; a short wait must NOT end the relay."""
    engine = _engine(max_silence_seconds=5.0)
    engine._last_audio_at = time.monotonic()  # audio just arrived
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(engine._silence_watcher(), timeout=1.0)


@pytest.mark.asyncio
async def test_twilio_audio_resets_silence_clock():
    """Inbound audio from the caller counts as activity."""
    engine = _engine(max_silence_seconds=0.1)
    engine._last_audio_at = time.monotonic() - 60.0

    sent: list[str] = []

    class _FakeOpenAIWS:
        async def send(self, payload: str) -> None:
            sent.append(payload)

    async def _audio():
        yield AudioChunk(data=b"\xff\xff\xff\xff", encoding="mulaw", sample_rate_hz=8000)

    await engine._forward_twilio_audio(_audio(), _FakeOpenAIWS())
    # After the chunk flowed, the silence clock must have been reset so the
    # watcher does not immediately close a live call.
    assert time.monotonic() - engine._last_audio_at < 5.0
    assert engine.session.bytes_in == 4
