"""Tests for the OpenAI Realtime relay (Phase 4.6 + 4.6.1).

SKIPPED at the module level since 2026-05-23 (Phase 6.7.2.2 hotfix).
The tests cover the Phase 4.6.1 ``end_call`` function tool — a graceful-
goodbye mechanism that the OpenAI Realtime API model could call to
terminate a phone-call session via function-calling. Phase 4.6.1
landed the feature at commit ``4e17cab``; the feature was REVERTED
at commit ``d83774a`` when ``realtime_relay.py`` was rolled back to
``a5d2b2e`` for OpenAI Realtime API GA schema compatibility (every
schema patch after that point hit a new OpenAI error mode; restoring
the working engine meant losing ``end_call``).

These tests are preserved as institutional documentation of the
intended ``end_call`` API contract. When the feature is re-added
to ``realtime_relay.py``, Phase 8 backlog task #203 calls for
unrolling this skip + restoring the ``END_CALL_TOOL`` import.

The ``# ruff: noqa: F821`` directive below silences ruff F821
(undefined-name) on the documentary ``END_CALL_TOOL`` references
in the test bodies (lines 123-125 + 283 onwards). The file is
intentionally in a documentation-of-reverted-API state; the F821
references are recording what the symbol was supposed to expose,
not real undefined-name bugs. See ``PHASE_06_7_GUARDS_AND_DEFECTS.md``
§7 for the advisory-step-hides-failure pattern that masked these
collection errors for months.
"""

# ruff: noqa: F821
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.voice.streaming.base import AudioChunk, StreamSession
from app.voice.streaming.realtime_relay import (
    DEFAULT_INSTRUCTIONS,
    DEFAULT_MODEL,
    DEFAULT_VOICE,
    OpenAIRealtimeEngine,
    RealtimeUnavailable,
)


pytestmark = pytest.mark.skip(
    reason=(
        "Phase 4.6.1 end_call function tool reverted at d83774a "
        "(realtime_relay.py rolled back to commit a5d2b2e for OpenAI "
        "Realtime API GA schema compatibility). Tests stale until "
        "end_call is re-added to realtime_relay.py. Phase 8 backlog "
        "task #203 calls for unrolling this skip when the feature "
        "returns. See PHASE_06_7_GUARDS_AND_DEFECTS.md §7 for the "
        "advisory-step-hides-failure pattern that masked these "
        "collection errors for months."
    )
)


def _session(stream_sid: str | None = "SM-test") -> StreamSession:
    return StreamSession(
        call_id="c-1",
        tenant_id="t",
        user_id="u",
        language="en-US",
        voice_id="ignored-by-realtime",
        stream_sid=stream_sid,
    )


# ---- defaults ------------------------------------------------------------


def test_default_personality_is_short_and_phone_appropriate():
    assert "phone" in DEFAULT_INSTRUCTIONS.lower()
    assert "concise" in DEFAULT_INSTRUCTIONS.lower() or "1-2 sentences" in DEFAULT_INSTRUCTIONS
    assert "end_call" in DEFAULT_INSTRUCTIONS  # Phase 4.6.1 — graceful goodbye


def test_default_model_is_a_realtime_revision():
    assert "realtime" in DEFAULT_MODEL
    assert "gpt-4o" in DEFAULT_MODEL


def test_default_voice_is_a_preset():
    assert DEFAULT_VOICE in {"alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse"}


# ---- env handling --------------------------------------------------------


@pytest.mark.asyncio
async def test_engine_raises_when_openai_api_key_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    engine = OpenAIRealtimeEngine(session=_session(), websocket=MagicMock())

    async def _no_audio():
        if False:
            yield AudioChunk(data=b"")

    with pytest.raises(RealtimeUnavailable):
        await engine.run(_no_audio())


def test_engine_picks_up_voice_and_model_from_env(monkeypatch):
    monkeypatch.setenv("OPENAI_REALTIME_VOICE", "shimmer")
    monkeypatch.setenv("OPENAI_REALTIME_MODEL", "gpt-4o-realtime-preview-2024-10-01")
    engine = OpenAIRealtimeEngine(session=_session(), websocket=MagicMock())
    assert engine.voice == "shimmer"
    assert engine.model == "gpt-4o-realtime-preview-2024-10-01"


def test_engine_explicit_args_beat_env(monkeypatch):
    monkeypatch.setenv("OPENAI_REALTIME_VOICE", "shimmer")
    engine = OpenAIRealtimeEngine(
        session=_session(),
        websocket=MagicMock(),
        voice="alloy",
        instructions="custom prompt",
    )
    assert engine.voice == "alloy"
    assert engine.instructions == "custom prompt"


# ---- protocol assembly ---------------------------------------------------


@pytest.mark.asyncio
async def test_session_config_uses_g711_ulaw_both_directions():
    engine = OpenAIRealtimeEngine(
        session=_session(),
        websocket=MagicMock(),
        instructions="t",
        voice="alloy",
    )
    sent: list[dict] = []

    class _FakeWS:
        async def send(self, payload):
            sent.append(json.loads(payload))

    await engine._send_session_config(_FakeWS())
    assert len(sent) == 1
    sess = sent[0]["session"]
    assert sess["input_audio_format"] == "g711_ulaw"
    assert sess["output_audio_format"] == "g711_ulaw"
    assert sess["voice"] == "alloy"
    assert sess["instructions"] == "t"
    assert sess["turn_detection"]["type"] == "server_vad"
    # Phase 4.6.1: end_call function tool must be registered.
    assert sess["tool_choice"] == "auto"
    tools = sess["tools"]
    assert any(t.get("name") == "end_call" for t in tools)


def test_end_call_tool_schema_is_self_describing():
    """The tool description must tell the model when to call it.

    The model only learns about a tool from its description + parameters.
    Empty descriptions cause silent tool misuse.
    """
    assert END_CALL_TOOL["type"] == "function"
    assert END_CALL_TOOL["name"] == "end_call"
    assert (
        "goodbye" in END_CALL_TOOL["description"].lower()
        or "conclu" in END_CALL_TOOL["description"].lower()
    )


# ---- opening greeting timing (Phase 4.6.1) -------------------------------


@pytest.mark.asyncio
async def test_opening_greeting_waits_for_stream_started_event():
    """The greeting must not fire until Twilio's ``start`` frame arrives.

    Before this fix the greeting was injected immediately and the AI's
    audio came back while ``stream_sid`` was still ``None`` —
    ``_forward_audio_delta`` then silently dropped every chunk and the
    callee heard nothing.
    """
    sess = _session(stream_sid=None)
    started_event = asyncio.Event()
    sess.stream_started = started_event

    engine = OpenAIRealtimeEngine(
        session=sess,
        websocket=MagicMock(),
        opening_message="Hi from Youtab",
    )

    sent_messages: list[dict] = []

    class _FakeWS:
        async def send(self, payload):
            sent_messages.append(json.loads(payload))

    fake_ws = _FakeWS()
    greeting = asyncio.create_task(engine._opening_greeting(fake_ws))
    # Give the greeting a moment — it must NOT have sent yet.
    await asyncio.sleep(0.05)
    assert sent_messages == [], "greeting fired before Twilio start was signalled"

    # Simulate the bridge receiving Twilio's ``start`` frame.
    started_event.set()
    await asyncio.wait_for(greeting, timeout=2.0)

    # Now both protocol messages should have been sent.
    assert any(m.get("type") == "conversation.item.create" for m in sent_messages)
    assert any(m.get("type") == "response.create" for m in sent_messages)


# ---- audio routing ------------------------------------------------------


@pytest.mark.asyncio
async def test_audio_delta_forwards_to_twilio_as_media_event():
    sess = _session()
    twilio_ws = MagicMock()
    twilio_ws.send_text = AsyncMock()
    engine = OpenAIRealtimeEngine(session=sess, websocket=twilio_ws)

    await engine._forward_audio_delta("aGVsbG8=")

    twilio_ws.send_text.assert_awaited_once()
    sent = json.loads(twilio_ws.send_text.call_args.args[0])
    assert sent["event"] == "media"
    assert sent["streamSid"] == "SM-test"
    assert sent["media"]["payload"] == "aGVsbG8="
    assert sess.bytes_out > 0


@pytest.mark.asyncio
async def test_audio_delta_skipped_when_stream_sid_not_yet_set():
    sess = _session(stream_sid=None)
    twilio_ws = MagicMock()
    twilio_ws.send_text = AsyncMock()
    engine = OpenAIRealtimeEngine(session=sess, websocket=twilio_ws)

    await engine._forward_audio_delta("AAA=")
    twilio_ws.send_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_speech_started_sends_clear_to_twilio_for_interruption():
    twilio_ws = MagicMock()
    twilio_ws.send_text = AsyncMock()
    engine = OpenAIRealtimeEngine(session=_session(), websocket=twilio_ws)

    await engine._send_twilio_clear()

    twilio_ws.send_text.assert_awaited_once()
    sent = json.loads(twilio_ws.send_text.call_args.args[0])
    assert sent["event"] == "clear"


# ---- turn correlation (Phase 4.6.1) --------------------------------------


@pytest.mark.asyncio
async def test_turn_correlation_pairs_user_transcript_with_response():
    """A user transcript that arrives BEFORE response.done must end up in
    the same turn record as the AI's response."""
    engine = OpenAIRealtimeEngine(session=_session(), websocket=MagicMock())

    # User says something — input_audio_transcription event arrives first.
    await engine._handle_event(
        "conversation.item.input_audio_transcription.completed",
        {"item_id": "item-1", "transcript": "Hello there"},
    )
    # Model creates a response targeting that user item.
    await engine._handle_event(
        "response.created",
        {"response": {"id": "resp-1"}},
    )
    # Delta + done.
    await engine._handle_event(
        "response.audio_transcript.done",
        {"response_id": "resp-1", "transcript": "Hi! How can I help?"},
    )
    # response.done schedules an emit-after-grace task. Drive it directly.
    engine._emit_turn("resp-1")

    assert len(engine.turns) == 1
    t = engine.turns[0]
    assert t["transcript"] == "Hello there"
    assert t["response"] == "Hi! How can I help?"


@pytest.mark.asyncio
async def test_empty_assistant_and_empty_user_does_not_emit_a_turn():
    """Protocol artefacts (both halves empty) must not pollute the timeline."""
    engine = OpenAIRealtimeEngine(session=_session(), websocket=MagicMock())
    await engine._handle_event("response.created", {"response": {"id": "ghost"}})
    # No deltas, no transcript — just force the emit path.
    engine._emit_turn("ghost")
    assert engine.turns == []


@pytest.mark.asyncio
async def test_assistant_only_turn_with_no_user_input_still_emits():
    """The opening greeting is the canonical case: AI speaks, user said
    nothing yet. We still want this in the timeline so the report shows
    what the AI said."""
    engine = OpenAIRealtimeEngine(session=_session(), websocket=MagicMock())
    await engine._handle_event(
        "response.created",
        {"response": {"id": "resp-greet"}},
    )
    await engine._handle_event(
        "response.audio_transcript.done",
        {"response_id": "resp-greet", "transcript": "Hi, this is Youtab."},
    )
    engine._emit_turn("resp-greet")

    assert len(engine.turns) == 1
    assert engine.turns[0]["transcript"] == ""
    assert engine.turns[0]["response"] == "Hi, this is Youtab."


# ---- graceful goodbye (Phase 4.6.1) --------------------------------------


@pytest.mark.asyncio
async def test_end_call_function_signals_relay_close():
    """When the model calls end_call, we set the close flag so the bridge
    tears down the WebSockets without the AI auto-greeting again."""
    engine = OpenAIRealtimeEngine(session=_session(), websocket=MagicMock())
    assert not engine._should_close.is_set()

    await engine._handle_event(
        "response.function_call_arguments.done",
        {"name": "end_call", "call_id": "fc-1", "arguments": '{"reason":"farewell"}'},
    )

    assert engine._should_close.is_set()


@pytest.mark.asyncio
async def test_non_end_call_function_does_not_close():
    engine = OpenAIRealtimeEngine(session=_session(), websocket=MagicMock())
    await engine._handle_event(
        "response.function_call_arguments.done",
        {"name": "some_other_tool", "call_id": "fc-2", "arguments": "{}"},
    )
    assert not engine._should_close.is_set()
