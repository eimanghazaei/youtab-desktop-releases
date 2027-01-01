"""Pin the two `session.update` fields that a live call proved missing.

Both bugs below shipped and stayed invisible for months, because the
realtime path never actually ran in production — the reverse proxy was
swallowing the WebSocket upgrade, so calls died in silence before the
model ever spoke. The first successful call, 2026-08-05, exposed both at
once:

* **Language was never sent.** The call declared ``en-US``. The model,
  handed 8 kHz mulaw with no language anchor, opened with
  ``"Bonjour ! Je ..."``. The session carried the language all along
  (``StreamSession.language``); nothing passed it to OpenAI.

* **Input transcription was never enabled.** ``audio.input`` had a
  format and turn detection but no ``transcription`` key, so
  ``conversation.item.input_audio_transcription.completed`` never fired.
  The call closed with ``transcripts: 0`` and every stored turn holding
  ``"transcript": ""`` — meaning the conversation report recorded what
  the agent said and nothing the caller said.

These tests assert the wire payload, not the internals, because the
payload is the actual contract with OpenAI.
"""

from __future__ import annotations

import json

import pytest

from app.voice.streaming.base import StreamSession
from app.voice.streaming.realtime_relay import (
    OpenAIRealtimeEngine,
    _short_code,
    _with_language_directive,
)


class _CapturingSocket:
    """Stands in for the OpenAI WebSocket; keeps what was sent."""

    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))


def _engine(language: str = "en-US") -> OpenAIRealtimeEngine:
    session = StreamSession(
        call_id="c1",
        tenant_id="t1",
        user_id="u1",
        language=language,
        voice_id="youtab_warm_female_en",
    )
    return OpenAIRealtimeEngine(
        session=session,
        websocket=None,  # never touched by _send_session_config
        instructions="You are Youtab.",
        language=language,
    )


async def _config_for(language: str) -> dict:
    sock = _CapturingSocket()
    await _engine(language)._send_session_config(sock)
    assert sock.sent, "no session.update was sent"
    return sock.sent[0]["session"]


# ---------------------------------------------------------------------------
# Bug 1 — language
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "must_mention"),
    [("en-US", "English"), ("fa-IR", "Persian"), ("nl-NL", "Dutch")],
)
async def test_session_instructions_pin_the_call_language(code, must_mention):
    cfg = await _config_for(code)
    instructions = cfg["instructions"]
    assert must_mention.lower() in instructions.lower(), (
        f"session.update for a {code} call never names {must_mention}. "
        "An unanchored model picks its own language — that is how an "
        "en-US call got answered in French."
    )


async def test_language_directive_still_allows_switching():
    """Pinning the opening must not make the agent monolingual."""
    text = _with_language_directive("persona", "nl-NL").lower()
    assert "switch" in text, (
        "the directive must license switching to the caller's language; "
        "a Dutch line reached by a Persian speaker has to follow them."
    )


async def test_persona_is_preserved_not_replaced():
    cfg = await _config_for("en-US")
    assert "You are Youtab." in cfg["instructions"], (
        "the language directive must append to the persona, not overwrite "
        "it — per-tenant system prompts live in that string."
    )


def test_language_falls_back_instead_of_raising_on_unknown_code():
    """An unrecognised code must never take a live call down."""
    text = _with_language_directive("persona", "xx-ZZ")
    assert "persona" in text and "LANGUAGE:" in text


@pytest.mark.parametrize(
    ("bcp47", "expected"), [("fa-IR", "fa"), ("en-US", "en"), ("nl", "nl"), ("", "en")]
)
def test_short_code_maps_bcp47_to_iso639_1(bcp47, expected):
    """Whisper rejects region-tagged codes; it wants the bare language."""
    assert _short_code(bcp47) == expected


# ---------------------------------------------------------------------------
# Bug 2 — input transcription
# ---------------------------------------------------------------------------


async def test_input_transcription_is_enabled():
    cfg = await _config_for("en-US")
    transcription = cfg["audio"]["input"].get("transcription")
    assert transcription, (
        "audio.input.transcription is missing. Without it OpenAI never "
        "emits input_audio_transcription.completed, so every call report "
        "stores the agent's words and none of the caller's."
    )
    assert transcription.get("model"), "transcription needs a model"


async def test_transcription_carries_no_language_hint():
    """This assertion is the inverse of the one it replaces, and the inversion
    is the point.

    The original pinned ``transcription.language`` to the caller's declared
    language, on the reasonable theory that a hint improves accuracy. Whisper
    does not treat it as a hint. Given ``en`` it decodes whatever it hears AS
    English: a callee's "الو" was stored as "bye bye" on 2026-08-13 — a
    greeting written down as a farewell, with nothing marking it uncertain.

    The full account is in
    ``test_the_transcript_must_not_invent_what_was_said.py``. Kept here so the
    file that pinned the old behaviour says why it no longer does.
    """
    cfg = await _config_for("fa-IR")
    assert "language" not in cfg["audio"]["input"]["transcription"]


# ---------------------------------------------------------------------------
# Regressions guarded around them
# ---------------------------------------------------------------------------


async def test_audio_formats_stay_pcmu_both_directions():
    """Twilio speaks mulaw 8k. Any other format silently produces noise."""
    cfg = await _config_for("en-US")
    assert cfg["audio"]["input"]["format"] == {"type": "audio/pcmu"}
    assert cfg["audio"]["output"]["format"] == {"type": "audio/pcmu"}


async def test_turn_detection_survived_the_transcription_insert():
    """The transcription key was added next to turn_detection — prove the
    neighbour is intact, since losing it disables interruption."""
    cfg = await _config_for("en-US")
    td = cfg["audio"]["input"]["turn_detection"]
    assert td["type"] == "server_vad"
    assert td["interrupt_response"] is True


# ---------------------------------------------------------------------------
# The opening message must survive the VAD race
# ---------------------------------------------------------------------------


def _engine_with_opening(message: str | None, language: str = "nl-NL"):
    session = StreamSession(
        call_id="c1",
        tenant_id="t1",
        user_id="u1",
        language=language,
        voice_id="youtab_warm_female_en",
    )
    return OpenAIRealtimeEngine(
        session=session,
        websocket=None,
        instructions="You are Youtab.",
        opening_message=message,
        language=language,
    )


async def test_call_purpose_is_in_the_session_instructions():
    """The reason the agent said "how can I help you" on a real call.

    The opening message was only ever sent as a one-shot
    ``response.create`` from ``_opening_greeting``. Server VAD runs with
    ``create_response=True``, so the callee's "hallo?" triggers a reply
    built from the SESSION instructions alone — which knew nothing about
    the message. Whoever wins that race, the purpose has to be present.
    """
    sock = _CapturingSocket()
    await _engine_with_opening("Zeg tegen Sam dat hij naar school moet.")._send_session_config(sock)
    instructions = sock.sent[0]["session"]["instructions"]
    assert "naar school" in instructions, (
        "the call's purpose never reached the session instructions, so a "
        "VAD-triggered first reply cannot know what the call is for"
    )


async def test_session_instructions_forbid_the_generic_opener():
    sock = _CapturingSocket()
    await _engine_with_opening("Zeg dat de afspraak verzet is.")._send_session_config(sock)
    # Compare lowercase to lowercase — the directive writes a capital "I".
    assert "how can i help you" in sock.sent[0]["session"]["instructions"].lower()


async def test_no_opening_message_leaves_instructions_alone():
    sock = _CapturingSocket()
    await _engine_with_opening(None)._send_session_config(sock)
    assert "PURPOSE OF THIS CALL" not in sock.sent[0]["session"]["instructions"]


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
async def test_blank_opening_message_is_treated_as_absent(blank):
    sock = _CapturingSocket()
    await _engine_with_opening(blank)._send_session_config(sock)
    assert "PURPOSE OF THIS CALL" not in sock.sent[0]["session"]["instructions"]


async def test_purpose_and_language_directives_coexist():
    """Adding the purpose must not push out the language anchor."""
    sock = _CapturingSocket()
    await _engine_with_opening("Bel even terug.", "nl-NL")._send_session_config(sock)
    instructions = sock.sent[0]["session"]["instructions"]
    assert "Dutch" in instructions
    assert "Bel even terug." in instructions
    assert "You are Youtab." in instructions
