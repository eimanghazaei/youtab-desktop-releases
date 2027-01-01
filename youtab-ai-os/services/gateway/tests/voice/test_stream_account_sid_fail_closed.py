"""Fail-closed Twilio authentication on the MediaStream WebSocket.

The stream socket has no JWT (Twilio cannot carry one). Its trust anchor is the
signed WebSocket upgrade; the client-supplied ``accountSid`` and ``callSid`` in
the ``start`` frame then bind that authenticated provider to the configured
account and exact stored call. The original guard

    if expected_sid and session.account_sid and session.account_sid != expected_sid:

silently accepted *every* stream when ``TWILIO_ACCOUNT_SID`` was unset, and the
``account_sid`` value is client-supplied, so an attacker who learns a call_id
could open a live stream unchecked or spoof the matching SID.

These tests prove invalid upgrades stop before DB/Agent/engine effects, then
drive valid upgrades to the ``start`` frame and prove mismatches remain
zero-effect while a fully bound stream preserves authorized Voice capability.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from app.voice.streaming import bridge
from app.voice.streaming import engine as engine_module
from app.voice.streaming.base import AudioChunk, Transcript
from fastapi import FastAPI, WebSocket
from starlette.testclient import TestClient, WebSocketDenialResponse
from starlette.websockets import WebSocketDisconnect


class _StubSession:
    """Minimal SQLAlchemy session stand-in: returns a fixed call row."""

    def __init__(self, row) -> None:
        self._row = row
        self.added = []
        self.commit_count = 0

    def get(self, _model, _pk):
        return self._row

    def close(self) -> None:
        pass

    def add(self, _row) -> None:
        self.added.append(_row)

    def commit(self) -> None:
        self.commit_count += 1


def _row() -> SimpleNamespace:
    return SimpleNamespace(
        id="call-1",
        provider="twilio",
        tenant_id="t-1",
        user_id="u-1",
        language="en-US",
        voice_id="youtab_warm_female_en",
        provenance={},
        message="Hello from Youtab.",
        recording_consent="consent_bypassed",
        call_instructions=None,
        external_call_sid="CA-test",
    )


def _setup(monkeypatch, receive_text) -> MagicMock:
    ws = MagicMock()
    ws.headers = {}
    ws.accept = AsyncMock()
    ws.send_denial_response = AsyncMock()
    ws.close = AsyncMock()
    ws.receive_text = receive_text

    monkeypatch.setattr(bridge, "SessionLocal", lambda: _StubSession(_row()))
    monkeypatch.setattr(bridge, "_load_agent_spec", lambda **kw: None)
    # Force the deterministic chain engine — no OpenAI key, no network.
    monkeypatch.setenv("LLM_BACKEND", "stt_tts_chain")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", "true")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return ws


def _start(account_sid: str, *, call_sid: str = "CA-test") -> str:
    return json.dumps(
        {
            "event": "start",
            "start": {
                "streamSid": "SM-test",
                "accountSid": account_sid,
                "callSid": call_sid,
            },
        }
    )


def _signed_upgrade(monkeypatch, *, signature: str | None = None) -> MagicMock:
    public_url = "wss://api.youtab.io/v1/voice/stream/call-1"
    token = "twilio-test-token"
    digest = hmac.new(token.encode(), public_url.encode(), hashlib.sha1).digest()
    valid_signature = base64.b64encode(digest).decode()

    ws = MagicMock()
    ws.headers = {"x-twilio-signature": signature or valid_signature}
    ws.url = SimpleNamespace(path="/v1/voice/stream/call-1", query="")
    ws.accept = AsyncMock()
    ws.send_denial_response = AsyncMock()
    ws.close = AsyncMock()
    ws.receive_text = AsyncMock()

    monkeypatch.setenv("PUBLIC_BASE_URL", "https://api.youtab.io")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", token)
    monkeypatch.delenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", raising=False)
    return ws


@pytest.mark.asyncio
async def test_invalid_upgrade_signature_has_no_db_agent_or_engine_effect(monkeypatch) -> None:
    """A forged socket is refused before accept and before any stateful work."""
    ws = _signed_upgrade(monkeypatch, signature="forged")
    session_opened = MagicMock(side_effect=AssertionError("DB must not open before auth"))
    agent_loaded = MagicMock(side_effect=AssertionError("Agent must not load before auth"))
    chain_built = MagicMock(side_effect=AssertionError("chain must not start before auth"))
    realtime_built = MagicMock(side_effect=AssertionError("realtime must not start before auth"))
    brain_turn = AsyncMock(side_effect=AssertionError("Brain must not run before auth"))
    monkeypatch.setattr(bridge, "SessionLocal", session_opened)
    monkeypatch.setattr(bridge, "_load_agent_spec", agent_loaded)
    monkeypatch.setattr(bridge, "_build_chain_engine", chain_built)
    monkeypatch.setattr(bridge, "OpenAIRealtimeEngine", realtime_built)
    monkeypatch.setattr(engine_module, "run_voice_brain_turn", brain_turn)

    await bridge.handle_twilio_stream(ws, "call-1")

    ws.accept.assert_not_awaited()
    session_opened.assert_not_called()
    agent_loaded.assert_not_called()
    chain_built.assert_not_called()
    realtime_built.assert_not_called()
    brain_turn.assert_not_awaited()
    ws.send_denial_response.assert_awaited_once()
    response = ws.send_denial_response.await_args.args[0]
    assert response.status_code == 403
    ws.close.assert_not_awaited()


def test_invalid_signature_is_an_http_handshake_denial_in_real_asgi(monkeypatch) -> None:
    """Before accept(), ASGI exposes an HTTP denial rather than a 4401 frame."""
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://api.youtab.io")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "secret")
    monkeypatch.delenv("ALLOW_UNSIGNED_TWILIO_WEBHOOKS", raising=False)
    app = FastAPI()

    @app.websocket("/v1/voice/stream/{call_id}")
    async def endpoint(websocket: WebSocket, call_id: str) -> None:
        await bridge.handle_twilio_stream(websocket, call_id)

    with TestClient(app) as client:
        with pytest.raises(WebSocketDenialResponse) as denied:
            with client.websocket_connect(
                "/v1/voice/stream/call-1",
                headers={"x-twilio-signature": "forged"},
            ):
                pass

    assert denied.value.status_code == 403


@pytest.mark.asyncio
async def test_media_before_authenticated_start_has_no_agent_or_engine_effect(monkeypatch) -> None:
    """Even a signed socket cannot send media before its call binding."""
    ws = _signed_upgrade(monkeypatch)
    ws.receive_text = AsyncMock(
        return_value=json.dumps({"event": "media", "media": {"payload": "AAAA"}})
    )
    session_opened = MagicMock(side_effect=AssertionError("DB must not open before start"))
    agent_loaded = MagicMock()
    chain_built = MagicMock()
    realtime_built = MagicMock()
    stream_opened = MagicMock()
    stream_closed = MagicMock()
    brain_turn = AsyncMock()
    monkeypatch.setattr(bridge, "SessionLocal", session_opened)
    monkeypatch.setattr(bridge, "_load_agent_spec", agent_loaded)
    monkeypatch.setattr(bridge, "_build_chain_engine", chain_built)
    monkeypatch.setattr(bridge, "OpenAIRealtimeEngine", realtime_built)
    monkeypatch.setattr(bridge, "_persist_stream_open", stream_opened)
    monkeypatch.setattr(bridge, "_persist_stream_close", stream_closed)
    monkeypatch.setattr(engine_module, "run_voice_brain_turn", brain_turn)

    await bridge.handle_twilio_stream(ws, "call-1")

    session_opened.assert_not_called()
    agent_loaded.assert_not_called()
    chain_built.assert_not_called()
    realtime_built.assert_not_called()
    stream_opened.assert_not_called()
    stream_closed.assert_not_called()
    brain_turn.assert_not_awaited()
    assert any(c.kwargs.get("code") == 4401 for c in ws.close.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["[]", "null", '"start"', "1"])
async def test_non_object_json_is_a_controlled_zero_effect_refusal(monkeypatch, wire) -> None:
    ws = _signed_upgrade(monkeypatch)
    ws.receive_text = AsyncMock(return_value=wire)
    session_opened = MagicMock(side_effect=AssertionError("DB must not open for invalid JSON"))
    monkeypatch.setattr(bridge, "SessionLocal", session_opened)

    await bridge.handle_twilio_stream(ws, "call-1")

    session_opened.assert_not_called()
    assert any(
        call.kwargs == {"code": 4401, "reason": "provider authentication failed"}
        for call in ws.close.await_args_list
    )


@pytest.mark.asyncio
async def test_valid_signed_and_bound_stream_starts_authorized_engine_once(monkeypatch) -> None:
    """Authenticated media crosses the real chain engine and Brain seam."""
    ws = _signed_upgrade(monkeypatch)
    reply_sent = asyncio.Event()
    receives = 0

    async def receive_text():
        nonlocal receives
        receives += 1
        if receives == 1:
            return _start("AC-correct")
        if receives == 2:
            return json.dumps(
                {
                    "event": "media",
                    "media": {"payload": base64.b64encode(b"voice").decode()},
                }
            )
        await asyncio.wait_for(reply_sent.wait(), timeout=1)
        return json.dumps({"event": "stop"})

    outbound: list[str] = []

    async def send_text(payload: str) -> None:
        outbound.append(payload)
        if '"event": "mark"' in payload:
            reply_sent.set()

    class OneTurnSTT:
        name = "one-turn"

        async def stream(self, audio, *, session):
            async for _chunk in audio:
                yield Transcript(text="authenticated voice", is_final=True)
                return

    tts_inputs: list[str] = []

    class OneChunkTTS:
        name = "one-chunk"

        async def synthesise(self, text, *, session):
            tts_inputs.append(text)
            yield AudioChunk(data=b"reply")

    ws.receive_text = AsyncMock(side_effect=receive_text)
    ws.send_text = AsyncMock(side_effect=send_text)
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC-correct")
    monkeypatch.setenv("LLM_BACKEND", "stt_tts_chain")
    row = _row()
    row.recording_consent = "granted"
    monkeypatch.setattr(bridge, "SessionLocal", lambda: _StubSession(row))

    agent_loaded = MagicMock(return_value=None)
    brain_calls: list[dict] = []

    async def run_brain_turn(**kwargs):
        brain_calls.append(kwargs)
        return SimpleNamespace(
            response="authorized reply",
            recalled_ids=["memory-1"],
            brain={"memory_written": False, "memory_disposition": "not_attempted"},
        )

    stream_opened = MagicMock()
    stream_closed = MagicMock()
    monkeypatch.setattr(bridge, "_load_agent_spec", agent_loaded)
    monkeypatch.setattr(bridge, "get_stt_provider", lambda: OneTurnSTT())
    monkeypatch.setattr(bridge, "get_tts_provider", lambda: OneChunkTTS())
    monkeypatch.setattr(engine_module, "run_voice_brain_turn", run_brain_turn)
    monkeypatch.setattr(bridge, "_persist_stream_open", stream_opened)
    monkeypatch.setattr(bridge, "_persist_stream_close", stream_closed)

    await bridge.handle_twilio_stream(ws, "call-1")

    ws.accept.assert_awaited_once()
    agent_loaded.assert_called_once_with(tenant_id="t-1", agent_name="planner")
    assert len(brain_calls) == 1
    brain_call = brain_calls[0]
    assert brain_call["utterance"] == "authenticated voice"
    assert brain_call["call_id"] == "call-1"
    assert brain_call["language"] == "en-US"
    assert brain_call["scope"].tenant_id == "t-1"
    assert brain_call["scope"].user_id == "u-1"
    assert tts_inputs == ["authorized reply"]
    assert any('"event": "media"' in payload for payload in outbound)
    assert any('"event": "mark"' in payload for payload in outbound)
    stream_opened.assert_called_once()
    stream_closed.assert_called_once()


@pytest.mark.asyncio
async def test_engine_constructor_failure_is_terminal_and_never_reports_open(monkeypatch) -> None:
    ws = _signed_upgrade(monkeypatch)
    ws.receive_text = AsyncMock(return_value=_start("AC-correct"))
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC-correct")
    monkeypatch.setenv("LLM_BACKEND", "stt_tts_chain")
    sessions: list[_StubSession] = []

    def session_factory():
        session = _StubSession(_row())
        sessions.append(session)
        return session

    monkeypatch.setattr(bridge, "SessionLocal", session_factory)
    monkeypatch.setattr(bridge, "_load_agent_spec", lambda **_kwargs: None)
    monkeypatch.setattr(
        bridge,
        "_build_chain_engine",
        MagicMock(side_effect=RuntimeError("provider construction failed")),
    )
    stream_opened = MagicMock()
    monkeypatch.setattr(bridge, "_persist_stream_open", stream_opened)

    await bridge.handle_twilio_stream(ws, "call-1")

    stream_opened.assert_not_called()
    failure_events = [event for session in sessions for event in session.added]
    assert len(failure_events) == 1
    assert failure_events[0].kind == "stream_failed"
    assert failure_events[0].payload == {"reason": "engine_start_failed"}
    assert sum(session.commit_count for session in sessions) == 1
    assert any(
        call.kwargs == {"code": 1011, "reason": "stream startup failed"}
        for call in ws.close.await_args_list
    )


@pytest.mark.asyncio
async def test_async_engine_initialization_failure_records_terminal_failure(monkeypatch) -> None:
    class EngineThatFailsDuringRun:
        turns = []

        async def run(self, _audio):
            await asyncio.sleep(0)
            raise RuntimeError("provider session failed")

    started = False

    async def receive_text():
        nonlocal started
        if not started:
            started = True
            return _start("AC-correct")
        await asyncio.Event().wait()
        return ""  # unreachable

    ws = _signed_upgrade(monkeypatch)
    ws.receive_text = AsyncMock(side_effect=receive_text)
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC-correct")
    monkeypatch.setenv("LLM_BACKEND", "stt_tts_chain")
    sessions: list[_StubSession] = []

    def session_factory():
        session = _StubSession(_row())
        sessions.append(session)
        return session

    monkeypatch.setattr(bridge, "SessionLocal", session_factory)
    monkeypatch.setattr(bridge, "_load_agent_spec", lambda **_kwargs: None)
    monkeypatch.setattr(bridge, "_build_chain_engine", lambda *_args: EngineThatFailsDuringRun())
    stream_opened = MagicMock()
    stream_closed = MagicMock()
    monkeypatch.setattr(bridge, "_persist_stream_open", stream_opened)
    monkeypatch.setattr(bridge, "_persist_stream_close", stream_closed)

    await bridge.handle_twilio_stream(ws, "call-1")

    stream_opened.assert_called_once()
    failure_events = [event for session in sessions for event in session.added]
    assert len(failure_events) == 1
    assert failure_events[0].kind == "stream_failed"
    assert failure_events[0].payload == {"reason": "engine_or_reader_failed"}
    assert sum(session.commit_count for session in sessions) == 1
    stream_closed.assert_called_once()
    assert any(
        call.kwargs == {"code": 1011, "reason": "stream runtime failed"}
        for call in ws.close.await_args_list
    )


@pytest.mark.asyncio
async def test_stream_closes_4401_when_account_sid_unset(monkeypatch) -> None:
    """A missing TWILIO_ACCOUNT_SID must refuse the stream, not accept it."""
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    ws = _setup(monkeypatch, AsyncMock(return_value=_start("AC_whatever")))
    session_opened = MagicMock(side_effect=AssertionError("DB must not open without account"))
    monkeypatch.setattr(bridge, "SessionLocal", session_opened)

    await bridge.handle_twilio_stream(ws, "call-1")

    session_opened.assert_not_called()
    closes = list(ws.close.await_args_list)
    assert any(c.kwargs.get("code") == 4401 for c in closes)
    assert any(c.kwargs.get("reason") == "provider authentication failed" for c in closes)


@pytest.mark.asyncio
async def test_stream_closes_4401_on_account_sid_mismatch(monkeypatch) -> None:
    """A wire accountSid that differs from the configured one must be refused."""
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC_correct")
    ws = _setup(monkeypatch, AsyncMock(return_value=_start("AC_wrong")))
    session_opened = MagicMock(side_effect=AssertionError("DB must not open on mismatch"))
    monkeypatch.setattr(bridge, "SessionLocal", session_opened)

    await bridge.handle_twilio_stream(ws, "call-1")

    session_opened.assert_not_called()
    closes = list(ws.close.await_args_list)
    assert any(c.kwargs.get("code") == 4401 for c in closes)
    assert any(c.kwargs.get("reason") == "provider authentication failed" for c in closes)


@pytest.mark.asyncio
async def test_call_sid_mismatch_has_no_agent_or_engine_effect(monkeypatch) -> None:
    """A signed stream for another Twilio call cannot select this call row."""
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC_correct")
    ws = _setup(
        monkeypatch,
        AsyncMock(return_value=_start("AC_correct", call_sid="CA-other")),
    )
    db = _StubSession(_row())
    agent_loaded = MagicMock()
    chain_built = MagicMock()
    realtime_built = MagicMock()
    stream_opened = MagicMock()
    stream_closed = MagicMock()
    monkeypatch.setattr(bridge, "SessionLocal", lambda: db)
    monkeypatch.setattr(bridge, "_load_agent_spec", agent_loaded)
    monkeypatch.setattr(bridge, "_build_chain_engine", chain_built)
    monkeypatch.setattr(bridge, "OpenAIRealtimeEngine", realtime_built)
    monkeypatch.setattr(bridge, "_persist_stream_open", stream_opened)
    monkeypatch.setattr(bridge, "_persist_stream_close", stream_closed)

    await bridge.handle_twilio_stream(ws, "call-1")

    agent_loaded.assert_not_called()
    chain_built.assert_not_called()
    realtime_built.assert_not_called()
    stream_opened.assert_not_called()
    stream_closed.assert_not_called()
    assert db.added == []
    assert db.commit_count == 0
    assert any(
        c.kwargs == {"code": 4401, "reason": "provider authentication failed"}
        for c in ws.close.await_args_list
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("media", [None, [], "not-an-object"])
async def test_nested_non_object_media_closes_without_brain_or_tts(monkeypatch, media) -> None:
    class AudioTriggeredSTT:
        name = "probe"

        async def stream(self, audio, *, session):
            async for _chunk in audio:
                yield Transcript(text="must never happen", is_final=True)

    class RecordingTTS:
        name = "probe"

        def __init__(self):
            self.calls = []

        async def synthesise(self, text, *, session):
            self.calls.append(text)
            yield AudioChunk(data=b"unexpected")

    ws = _setup(
        monkeypatch,
        AsyncMock(
            side_effect=[
                _start("AC-correct"),
                json.dumps({"event": "media", "media": media}),
            ]
        ),
    )
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC-correct")
    row = _row()
    row.recording_consent = "granted"
    monkeypatch.setattr(bridge, "SessionLocal", lambda: _StubSession(row))
    brain_turn = AsyncMock()
    tts = RecordingTTS()
    monkeypatch.setattr(bridge, "get_stt_provider", lambda: AudioTriggeredSTT())
    monkeypatch.setattr(bridge, "get_tts_provider", lambda: tts)
    monkeypatch.setattr(engine_module, "run_voice_brain_turn", brain_turn)
    monkeypatch.setattr(bridge, "_persist_stream_open", MagicMock())
    monkeypatch.setattr(bridge, "_persist_stream_close", MagicMock())

    await bridge.handle_twilio_stream(ws, "call-1")

    brain_turn.assert_not_awaited()
    assert tts.calls == []


@pytest.mark.asyncio
async def test_stream_allows_matching_account_sid(monkeypatch) -> None:
    """A matching accountSid passes the check — no 4401 close is issued."""
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC_correct")
    ws = _setup(
        monkeypatch,
        AsyncMock(side_effect=[_start("AC_correct"), WebSocketDisconnect()]),
    )

    await bridge.handle_twilio_stream(ws, "call-1")

    closes = list(ws.close.await_args_list)
    assert not any(c.kwargs.get("code") == 4401 for c in closes)
