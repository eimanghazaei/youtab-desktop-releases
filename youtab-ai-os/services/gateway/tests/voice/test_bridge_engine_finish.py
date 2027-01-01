"""Regression: the bridge must close the WebSocket when the engine finishes.

The call used to hang with nobody able to hang it up. ``handle_twilio_stream``
ran a reader loop that only watched Twilio's MediaStream events
(``receive_text`` until ``stop``/disconnect). The conversation engine ran as a
separate task; when it decided the call was over on its own — silence
exhausted, budget kill-switch, agent farewell — ``consumer_task`` finished but
nobody told the reader loop. The WebSocket stayed open, Twilio kept the call
alive, and the call hung until Twilio's own (long) timeout.

This test drives the handler with a fake WebSocket that never sends ``stop``
and a fake engine whose ``run()`` returns immediately, then asserts the
handler closes the WebSocket on its own. Before the fix the handler never
returned; after it, the engine's completion is observed and the socket is
closed so Twilio tears the call down.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from app.voice.streaming import bridge


class _EngineThatFinishesImmediately:
    """Engine whose ``run()`` returns at once — as if the conversation
    reached a terminal state (farewell, silence exhausted, budget)."""

    turns = []

    async def run(self, audio_iter):
        return


class _StubSession:
    """SQLAlchemy session stand-in returning a consent-bypassed call row."""

    def __init__(self) -> None:
        self._row = MagicMock()
        self._row.id = "call-1"
        self._row.provider = "twilio"
        self._row.tenant_id = "tenant-1"
        self._row.user_id = "user-1"
        self._row.language = "en-US"
        self._row.voice_id = None
        self._row.message = "Hello"
        self._row.call_instructions = None
        self._row.provenance = {}
        self._row.recording_consent = "consent_bypassed"
        self._row.external_call_sid = "CA-test"

    def get(self, _model, _pk):
        return self._row

    def add(self, _row):
        pass

    def commit(self):
        pass

    def close(self):
        pass


@pytest.mark.asyncio
async def test_engine_finish_closes_websocket_without_twilio_stop(monkeypatch):
    """The engine ending on its own must close the socket, not hang the call."""

    ws = MagicMock()
    ws.headers = {}
    ws.accept = AsyncMock()
    # Twilio never sends `stop` and never disconnects — the engine has to
    # end the call by itself. receive_text blocks forever.
    started = False

    async def receive_text():
        nonlocal started
        if not started:
            started = True
            return json.dumps(
                {
                    "event": "start",
                    "start": {
                        "streamSid": "SM-test",
                        "accountSid": "AC-test",
                        "callSid": "CA-test",
                    },
                }
            )
        await asyncio.Event().wait()
        return ""  # unreachable; satisfies the callable's concrete return type

    ws.receive_text = AsyncMock(side_effect=receive_text)
    ws.close = AsyncMock()
    ws.send_text = AsyncMock()

    monkeypatch.setattr(bridge, "SessionLocal", lambda: _StubSession())
    monkeypatch.setattr(
        bridge, "_build_chain_engine", lambda *a, **k: _EngineThatFinishesImmediately()
    )
    monkeypatch.setenv("LLM_BACKEND", "stt_tts_chain")
    monkeypatch.setenv("STT_PROVIDER", "echo")
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC-test")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", "true")

    # If the fix regresses, the handler awaits receive_text forever and this
    # wait_for times out — the call would hang in production too.
    await asyncio.wait_for(bridge.handle_twilio_stream(ws, "call-1"), timeout=5)

    ws.accept.assert_awaited_once()
    # The engine finished, so the bridge must have closed the WebSocket —
    # that close is what tells Twilio to tear the call down.
    ws.close.assert_awaited()
    # And the close must have happened at least once with no error payload.
    close_kwargs = [c.kwargs for c in ws.close.await_args_list]
    assert close_kwargs, "websocket.close must be called when the engine ends the call"
    assert all(
        k.get("code") not in (4003, 4004, 4401) for k in close_kwargs
    ), "the close must be a normal teardown, not a protocol refusal"


@pytest.mark.asyncio
async def test_engine_finish_cancels_pending_reader(monkeypatch):
    """When the engine ends first, the reader task must be cancelled — the
    handler must not leak a task blocked on receive_text."""

    ws = MagicMock()
    ws.headers = {}
    ws.accept = AsyncMock()
    started = False

    async def receive_text():
        nonlocal started
        if not started:
            started = True
            return json.dumps(
                {
                    "event": "start",
                    "start": {
                        "streamSid": "SM-test",
                        "accountSid": "AC-test",
                        "callSid": "CA-test",
                    },
                }
            )
        await asyncio.Event().wait()
        return ""  # unreachable; satisfies the callable's concrete return type

    ws.receive_text = AsyncMock(side_effect=receive_text)
    ws.close = AsyncMock()
    ws.send_text = AsyncMock()

    monkeypatch.setattr(bridge, "SessionLocal", lambda: _StubSession())
    monkeypatch.setattr(
        bridge, "_build_chain_engine", lambda *a, **k: _EngineThatFinishesImmediately()
    )
    monkeypatch.setenv("LLM_BACKEND", "stt_tts_chain")
    monkeypatch.setenv("STT_PROVIDER", "echo")
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC-test")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", "true")

    await asyncio.wait_for(bridge.handle_twilio_stream(ws, "call-1"), timeout=5)

    # The handler returned, which is only possible if the blocked reader was
    # cancelled. No further assertion needed beyond completion without
    # timeout — that is the regression being guarded.
    assert ws.close.await_count >= 1
