"""Regression: WebSocket subprotocol negotiation must echo the client's offer.

A prior version of ``app/voice/streaming/bridge.py`` called
``websocket.accept(subprotocol="twilio")`` unconditionally. Twilio's
MediaStreams WebSocket either offers no subprotocol or offers
``audio.twilio.com`` — never ``twilio`` — so per RFC 6455 our reply
violated the negotiation. Twilio closed the connection within ~100ms
with error 31924 (Stream - WebSocket - Bad Subprotocol). Symptom on the
phone: the call connected, the callee heard silence for ~5s, the line
dropped. ``voice_call_events`` showed
``stream_opened → stream_closed (bytes_in=0, n_turns=0)`` adjacent in time.

This test exercises the accept path with three Twilio-realistic headers
and asserts we accept correctly each time. The test uses a hand-rolled
FastAPI app + ``TestClient`` so it doesn't depend on the real Twilio
infra — just the negotiation logic.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.voice.streaming import bridge


@pytest.mark.asyncio
async def test_accept_with_no_offered_subprotocol(monkeypatch):
    """Twilio offers no Sec-WebSocket-Protocol → accept with none."""
    ws = MagicMock()
    ws.headers = {}
    ws.accept = AsyncMock()
    ws.receive_text = AsyncMock(side_effect=Exception("stop"))
    ws.close = AsyncMock()
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", "true")

    # Short-circuit the rest of the handler so we only test accept().
    monkeypatch.setattr(bridge, "SessionLocal", lambda: _StubSession(call_id="missing"))
    try:
        await bridge.handle_twilio_stream(ws, "missing")
    except Exception:
        pass

    ws.accept.assert_awaited_once()
    # The call must have NO subprotocol kwarg or it must be omitted/None.
    _, kwargs = ws.accept.call_args
    assert kwargs.get("subprotocol") in (None, "")


@pytest.mark.asyncio
async def test_accept_echoes_offered_subprotocol(monkeypatch):
    """Twilio offers 'audio.twilio.com' → server confirms the same value."""
    ws = MagicMock()
    ws.headers = {"sec-websocket-protocol": "audio.twilio.com"}
    ws.accept = AsyncMock()
    ws.receive_text = AsyncMock(side_effect=Exception("stop"))
    ws.close = AsyncMock()
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", "true")

    monkeypatch.setattr(bridge, "SessionLocal", lambda: _StubSession(call_id="missing"))
    try:
        await bridge.handle_twilio_stream(ws, "missing")
    except Exception:
        pass

    ws.accept.assert_awaited_once()
    _, kwargs = ws.accept.call_args
    assert kwargs.get("subprotocol") == "audio.twilio.com"


@pytest.mark.asyncio
async def test_accept_picks_first_when_multiple_offered(monkeypatch):
    """If the client offers multiple subprotocols, confirm the first one."""
    ws = MagicMock()
    ws.headers = {"sec-websocket-protocol": "audio.twilio.com, twilio"}
    ws.accept = AsyncMock()
    ws.receive_text = AsyncMock(side_effect=Exception("stop"))
    ws.close = AsyncMock()
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", "true")

    monkeypatch.setattr(bridge, "SessionLocal", lambda: _StubSession(call_id="missing"))
    try:
        await bridge.handle_twilio_stream(ws, "missing")
    except Exception:
        pass

    ws.accept.assert_awaited_once()
    _, kwargs = ws.accept.call_args
    assert kwargs.get("subprotocol") == "audio.twilio.com"


@pytest.mark.asyncio
async def test_accept_never_hardcodes_twilio_subprotocol(monkeypatch):
    """The smoking-gun regression: must never reply 'twilio' when not offered."""
    ws = MagicMock()
    ws.headers = {}  # client offers nothing
    ws.accept = AsyncMock()
    ws.receive_text = AsyncMock(side_effect=Exception("stop"))
    ws.close = AsyncMock()
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", "true")

    monkeypatch.setattr(bridge, "SessionLocal", lambda: _StubSession(call_id="missing"))
    try:
        await bridge.handle_twilio_stream(ws, "missing")
    except Exception:
        pass

    _, kwargs = ws.accept.call_args
    assert kwargs.get("subprotocol") != "twilio", (
        "bridge must not hardcode subprotocol='twilio' — it triggers Twilio "
        "error 31924 (Stream - WebSocket - Bad Subprotocol)"
    )


# ---------------------------------------------------------------------------


class _StubSession:
    """Minimal SQLAlchemy session stand-in: returns None for any .get()."""

    def __init__(self, call_id: str) -> None:
        self.call_id = call_id

    def get(self, _model, _pk):
        return None

    def close(self):
        pass

    def add(self, _row):
        pass

    def commit(self):
        pass
