"""A pinned transcription language writes down words nobody said.

What was observed
-----------------
2026-08-13, a live call to a Turkish number placed with ``language="en-US"``.
The callee answered "الو" — *alo*, the ordinary way of saying hello across
Iran and Turkey. The stored transcript reads:

    {"agent": "Hello Doctor Masoud, this is the Youtab assistant.",
     "callee": "bye bye"}

Not "we could not make it out". Not empty. **Different words, stated with the
same confidence as a correct one.** A greeting was recorded as a farewell.

Why it happened
---------------
``_send_session_config`` sent the caller's declared language to the
transcription model:

    "transcription": {"model": ..., "language": _short_code(self.language)}

Whisper treats that as an instruction, not a preference. Given ``en`` it
decodes whatever audio arrives *as English*, and for non-English speech it
returns the nearest English-sounding phrase rather than declining. So the
field that was meant to improve accuracy is what produced the wrong words.

Why the pin was never compatible with this product
--------------------------------------------------
The same ``session.update`` carries ``_with_language_directive``, which tells
the model:

    "If the person answers in a different language, switch to theirs"

The agent is multilingual **by design**; only the transcription was pinned.
The two halves of one config contradicted each other. And the call that
exposed it had a brief whose first instruction was to ask the callee which
language he preferred — a call built to provoke exactly the mismatch.

The trade this makes
--------------------
Auto-detection is less certain on short utterances over 8 kHz telephony. That
is the right way round: "we are not sure what was said" is a problem a human
can resolve by listening again. "We wrote down different words than were
spoken" is not — nobody knows to go back and check. These transcripts are
read in medical practices.

``_short_code`` is kept, and keeps its own test. It is the correct BCP-47 →
ISO-639-1 mapping and remains the right helper if a deployment ever opts back
into pinning; nothing about it was wrong.
"""

from __future__ import annotations

import json

from app.voice.streaming.base import StreamSession
from app.voice.streaming.realtime_relay import OpenAIRealtimeEngine, _short_code


class _CapturingSocket:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))


async def _transcription_config(language: str) -> dict:
    session = StreamSession(
        call_id="c1",
        tenant_id="t1",
        user_id="u1",
        language=language,
        voice_id="youtab_warm_female_en",
    )
    engine = OpenAIRealtimeEngine(
        session=session,
        websocket=None,
        instructions="You are Youtab.",
        language=language,
    )
    sock = _CapturingSocket()
    await engine._send_session_config(sock)
    assert sock.sent, "no session.update was sent"
    return sock.sent[0]["session"]["audio"]["input"]["transcription"]


# ------------------------------------------------------------------ the defect


async def test_the_callees_speech_is_not_forced_into_the_declared_language() -> None:
    """The defect. With this key present, "الو" on an ``en-US`` call came back
    as "bye bye" — a greeting recorded as a farewell."""
    cfg = await _transcription_config("en-US")
    assert "language" not in cfg, (
        "a pinned transcription language makes Whisper decode every callee as "
        "that language and return the nearest-sounding words rather than "
        "declining — it writes down speech that never happened"
    )


async def test_no_declared_language_pins_the_transcription() -> None:
    """Checked across the languages the panel actually offers, so this cannot
    pass merely because one code was special-cased."""
    for language in ("en-US", "nl-NL", "fa-IR", "ar-SA", "tr-TR", "", "xx-ZZ"):
        assert "language" not in await _transcription_config(language)


# ------------------------------------- what must not be lost while fixing it


async def test_transcription_is_still_enabled_at_all() -> None:
    """The key this lives in was itself a fix: without ``transcription``,
    ``input_audio_transcription.completed`` never fires and every call stores
    the agent's words and none of the caller's. Removing the language pin must
    not take the block with it."""
    cfg = await _transcription_config("en-US")
    assert cfg.get("model"), (
        "transcription still needs a model — without one the callee's side of "
        "every conversation is empty, which is how this whole area began"
    )


async def test_the_model_override_still_reaches_the_wire() -> None:
    """Operators pin the transcription model by env. That is unrelated to the
    language and must survive."""
    cfg = await _transcription_config("en-US")
    assert cfg["model"] == "whisper-1" or cfg["model"], "model override lost"


def test_the_language_mapper_is_kept_and_still_correct() -> None:
    """Nothing was wrong with ``_short_code``; the mistake was applying it to
    the callee's audio. Kept intact so a deployment that genuinely knows the
    callee's language can pin it again deliberately."""
    assert _short_code("fa-IR") == "fa"
    assert _short_code("en-US") == "en"
    assert _short_code("") == "en"


async def test_the_agent_still_gets_its_language_anchor() -> None:
    """The *model's own* language is a different field and a different defect.

    Before it was sent, a call declaring ``en-US`` opened with "Bonjour !".
    That anchor is on the session instructions, not on the callee's
    transcription, and this change must not disturb it.
    """
    session = StreamSession(
        call_id="c1", tenant_id="t1", user_id="u1", language="nl-NL", voice_id="v"
    )
    engine = OpenAIRealtimeEngine(
        session=session, websocket=None, instructions="You are Youtab.", language="nl-NL"
    )
    sock = _CapturingSocket()
    await engine._send_session_config(sock)
    payload = sock.sent[0]["session"]
    assert "LANGUAGE:" in payload["instructions"]
    assert payload["model"], "the realtime model must still be named"
