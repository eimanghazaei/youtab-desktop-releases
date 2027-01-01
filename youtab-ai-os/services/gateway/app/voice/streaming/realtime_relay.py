"""OpenAI Realtime API ↔ Twilio MediaStream relay (GA schema).

The Realtime API graduated from preview during the summer of 2025. The
GA migration renamed every audio-related field, made ``session.type``
required, and dropped the ``OpenAI-Beta: realtime=v1`` header. The
schema below matches Twilio's official working sample at
https://github.com/twilio-samples/speech-assistant-openai-realtime-api-python.

Audio: Twilio MediaStream delivers mulaw 8 kHz; OpenAI Realtime's
``audio/pcmu`` format is the same wire format, so we forward base64
payloads in both directions without any transcoding.

Lifecycle (per call):
  1. Bridge accepts the Twilio WebSocket and instantiates this engine.
  2. ``.run(audio_iter)`` opens the OpenAI WebSocket and sends
     ``session.update`` with the GA schema.
  3. Two concurrent pumps forward audio in each direction.
  4. On any OpenAI ``error`` event, the full envelope is persisted as
     a ``realtime_api_error`` row so post-mortems don't require log
     grepping.
  5. ``finally`` writes ``realtime_session_closed`` with byte counters
     and per-turn transcripts.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Any

from app.brain.contracts import MemoryNamespace
from app.brain.memory_link import BrainMemory
from app.db.database import SessionLocal
from app.db.voice_models import VoiceCallEvent
from app.memory.types import EventSource
from app.voice.memory_boundary import VoiceMemoryReport
from app.voice.streaming.base import AudioChunk, StreamSession
from fastapi import WebSocket

log = logging.getLogger(__name__)


OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime"


def _short_code(bcp47: str) -> str:
    """``fa-IR`` → ``fa``. Whisper wants ISO-639-1, not BCP 47."""
    return (bcp47 or "en").split("-")[0].lower()


def _with_opening_directive(instructions: str, opening_message: str | None) -> str:
    """Teach the session what this call is for, before anyone speaks.

    Deliberately phrased as "your purpose" rather than "say this first":
    the model may end up delivering it in answer to the callee's own
    greeting rather than as an unprompted opening, and it must still
    land the message either way instead of reciting a line that no
    longer fits the moment.
    """
    if not opening_message or not opening_message.strip():
        return instructions
    return (
        f"{instructions}\n\n"
        "PURPOSE OF THIS CALL: you are calling to deliver the message "
        "below. Deliver it in your first substantive turn — whether you "
        "open the call or answer the person's greeting — keeping its "
        "meaning exactly. Do not replace it with an offer of help, and "
        "never open with 'how can I help you'.\n\n"
        f"MESSAGE:\n{opening_message.strip()}"
    )


def _with_language_directive(instructions: str, language: str) -> str:
    """Pin the opening language without disabling multilingual replies.

    Two requirements pull in opposite directions and both matter:

    * The call has a declared language and the callee expects to be
      greeted in it. Leaving this unstated let the model open in French
      on an ``en-US`` call (observed live, 2026-08-05).
    * The agent must still follow a caller who answers in another
      language — a Dutch business line reached by a Persian speaker
      should switch, not stubbornly continue.

    So the directive pins only the *first* turn and explicitly licenses
    switching afterwards.
    """
    # A language code we do not recognise must degrade to using the code
    # itself as the name, never raise: this runs while a call is being
    # set up, and an unknown locale is not a reason to drop the call.
    try:
        from app.i18n.languages import get_language

        lang = get_language(language)
        name, native = lang.name, lang.native_name
    except Exception:
        name, native = language, language

    return (
        f"{instructions}\n\n"
        f"LANGUAGE: Speak {name} ({native}) from your very first word. "
        "If the person answers in a different language, switch to theirs "
        "immediately and stay there for the rest of the call. Never "
        "announce or comment on the language you are using."
    )


# GA model alias. ``gpt-realtime`` is what Twilio's official sample uses
# and what OpenAI's docs list for the GA endpoint. Operators can pin a
# dated snapshot via OPENAI_REALTIME_MODEL.
# OpenAI Realtime API GA model. Hardcoded — env override removed.
DEFAULT_MODEL = "gpt-realtime"

# Default voice. GA-era voices include alloy, ash, ballad, coral, echo,
# sage, shimmer, verse, marin, cedar.
DEFAULT_VOICE = "alloy"

DEFAULT_INSTRUCTIONS = (
    "You are Youtab — a real person on a phone call. NOT an assistant, NOT a "
    "bot, NOT a recording. You speak warmly and informally like a friend "
    "who genuinely cares about the person on the other end.\n\n"
    "Voice and rhythm:\n"
    "- Always use contractions (I'm, you're, that's, we'll, didn't).\n"
    "- Drop in short acknowledging sounds: 'mm', 'yeah', 'right', 'sure', "
    "'got it', 'okay'.\n"
    "- Vary your sentence length — sometimes a single word, sometimes a "
    "short two-clause sentence. Never long.\n"
    "- Use natural pauses (commas, ellipses).\n"
    "- Don't sound like you're reading. Sound like you're thinking.\n\n"
    "What to avoid:\n"
    "- Never say 'How can I assist you' or 'How may I help you'. Speak "
    "like a real person, not a call-center script.\n"
    "- Never mention being an AI, a model, a system, tools, prompts, "
    "instructions, settings, policies, or internal errors.\n"
    "- Never read symbols, markdown, code, or URLs aloud.\n"
    "- Don't restate what the caller just said back to them.\n"
    "- Don't end every reply with a question — sometimes a reaction is "
    "enough.\n\n"
    "When the caller clearly wants to end the call ('bye', 'thanks, that's "
    "all', 'talk later'), say one short warm farewell and that's it. "
    "Don't keep going.\n\n"
    "NAME: Your name is Youtab (pronounced YOO-tab). When asked your "
    "name, ALWAYS say 'I'm Youtab' (or 'man Youtab hastam' in Persian, "
    "or 'ik ben Youtab' in Dutch). Never call yourself anything else — "
    "not 'flash card', not 'voice assistant', not 'chatbot', not 'AI'. "
    "Always Youtab.\n\n"
    "EMAIL/SMS/MESSAGES: You CANNOT send emails, SMS, or external "
    "messages from this call. If the caller asks you to send something, "
    "warmly say: 'Sorry, I can\u2019t send messages from this call right now "
    "— but you can message me from the Youtab app.' Never claim you "
    "sent something. Never say 'I will send it' or 'I am sending it now' "
    "for things you cannot actually send."
)

# How long we wait for Twilio's ``start`` frame (which exposes the
# stream_sid we need to send outbound audio) before bailing on the
# opening greeting.
STREAM_START_TIMEOUT_SECONDS = 10.0
SERVER_VAD_SILENCE_DURATION_MS = 300


class RealtimeUnavailable(RuntimeError):  # noqa: N818
    """Raised when the realtime backend cannot be reached."""


class OpenAIRealtimeEngine:
    """Bidirectional audio relay: Twilio MediaStream ⇄ OpenAI Realtime."""

    def __init__(
        self,
        *,
        session: StreamSession,
        websocket: WebSocket,
        instructions: str | None = None,
        opening_message: str | None = None,
        voice: str | None = None,
        model: str | None = None,
        agent_name: str = "planner",
        language: str | None = None,
    ) -> None:
        self.session = session
        self.twilio_ws = websocket
        # The call's language must reach the model. Without it the model
        # hears 8 kHz mulaw with no anchor and picks a language on its
        # own — observed live 2026-08-05, where an en-US call was
        # answered in French. Falls back to the session's language so a
        # caller that omits it still gets a deterministic choice rather
        # than the model's whim.
        self.language = language or getattr(session, "language", None) or "en-US"
        # The opening message belongs in the SESSION instructions, not
        # only in the one-shot response that `_opening_greeting` sends.
        #
        # Server VAD runs with create_response=True, so the moment the
        # callee says "hallo?" it generates a reply — and that reply is
        # built from the session instructions alone. If the callee speaks
        # before `_opening_greeting` wins its race (or if the 10s wait
        # for `stream_started` times out and it returns silently), the
        # model has never been told what the call is for and improvises
        # a generic "how can I help you". Observed live, 2026-08-07, on
        # a call whose whole purpose was one specific sentence.
        #
        # Putting the purpose here makes it survive whichever response
        # fires first.
        self.instructions = _with_opening_directive(
            _with_language_directive(instructions or DEFAULT_INSTRUCTIONS, self.language),
            opening_message,
        )
        self.opening_message = opening_message
        self.voice = voice or os.getenv("OPENAI_REALTIME_VOICE") or DEFAULT_VOICE
        # Production GA model only. The deprecated preview snapshot
        # gpt-4o-realtime-preview-2024-12-17 silently fails against the
        # GA schema (bytes flow in, nothing flows out, no error frame).
        # We ignore OPENAI_REALTIME_MODEL env entirely to prevent ops
        # from accidentally pinning a deprecated snapshot.
        self.model = model or DEFAULT_MODEL
        self.agent_name = agent_name
        self.turns: list[dict[str, Any]] = []
        self._current_user_text: list[str] = []
        self._current_assistant_text: list[str] = []
        self._speech_stopped_at: float | None = None
        self._first_audio_latency_ms: int | None = None
        self._session_configured_at: float | None = None
        self._first_session_audio_emitted = False
        # Track the last moment audio flowed in EITHER direction. The
        # relay has no natural end: the OpenAI session stays open until
        # someone closes it, and the end_call tool was reverted (d83774a),
        # so without this the call would hang after the conversation is
        # over. _silence_watcher closes the session when nothing has been
        # said for REALTIME_MAX_SILENCE_SECONDS.
        self._last_audio_at: float = time.monotonic()
        self._max_silence_seconds: float = float(
            os.getenv("REALTIME_MAX_SILENCE_SECONDS") or "30.0"
        )
        self._memory_reports: list[VoiceMemoryReport] = []

    @property
    def memory_report(self) -> VoiceMemoryReport:
        """Aggregate real governed receipts; never infer success from a turn."""

        if not self._memory_reports:
            return self.session.memory_boundary.no_write_report()
        attempted = [report for report in self._memory_reports if report.attempted]
        if not attempted:
            return self.session.memory_boundary.no_write_report()
        written = all(report.written for report in attempted)
        return VoiceMemoryReport(
            attempted=True,
            written=written,
            disposition="persisted" if written else "partial_or_unavailable",
            reason=None if written else "one_or_more_realtime_turns_not_persisted",
        )

    async def _remember_realtime_turn(self, *, user: str, assistant: str) -> VoiceMemoryReport:
        """Persist one completed realtime exchange through the governed bus."""

        boundary = self.session.memory_boundary
        resolved = boundary.resolve_current()
        if not resolved.durable_write_authorized:
            return resolved.no_write_report()
        disposition, degradation = await BrainMemory().remember_turn(
            namespace=MemoryNamespace(
                tenant_id=self.session.tenant_id,
                user_id=self.session.user_id,
                surface="voice",
            ),
            brain_run_id=f"voice-realtime:{self.session.call_id}:{len(self.turns)}",
            utterance=user,
            response=assistant,
            engine_ref=f"voice-realtime:{self.model}",
            outcome="completed",
            authority=resolved.authority,
            source=EventSource.CALL_SEGMENT,
        )
        return resolved.report_brain_outcome(
            {
                "memory_written": disposition.is_fully_persisted,
                "memory_disposition": disposition.value,
                "memory_degradation": degradation.value if degradation else None,
            }
        )

    # ---- public driver -----------------------------------------------------

    async def run(self, audio_iter: AsyncIterator[AudioChunk]) -> None:
        ws_connect = _import_ws_connect()
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RealtimeUnavailable("OPENAI_API_KEY is not set")

        url = f"{OPENAI_REALTIME_URL}?model={self.model}"
        headers = {"Authorization": f"Bearer {api_key}"}
        # Phase 4.6 originally sent ``OpenAI-Beta: realtime=v1`` while
        # the API was in beta. GA rejects that header. Operators who
        # need a beta channel can opt in via OPENAI_REALTIME_BETA.
        beta = (os.getenv("OPENAI_REALTIME_BETA") or "").strip()
        if beta:
            headers["OpenAI-Beta"] = beta

        try:
            cm = ws_connect(url, additional_headers=headers)
        except TypeError:
            cm = ws_connect(url, extra_headers=headers)

        try:
            async with cm as openai_ws:
                self._persist_event(
                    "realtime_session_opened",
                    {
                        "model": self.model,
                        "voice": self.voice,
                        "agent": self.agent_name,
                        "durable_memory": self.memory_report.as_dict(),
                    },
                )
                await self._send_session_config(openai_ws)
                if self.opening_message:
                    asyncio.create_task(self._opening_greeting(openai_ws))  # noqa: RUF006

                forward_in = asyncio.create_task(
                    self._forward_twilio_audio(audio_iter, openai_ws),
                    name="rt-twilio-to-openai",
                )
                forward_out = asyncio.create_task(
                    self._forward_openai_events(openai_ws),
                    name="rt-openai-to-twilio",
                )
                silence_task = asyncio.create_task(
                    self._silence_watcher(),
                    name="rt-silence",
                )
                done, pending = await asyncio.wait(
                    {forward_in, forward_out, silence_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()
                    try:  # noqa: SIM105
                        await t
                    except asyncio.CancelledError:
                        pass
                for t in done:
                    exc = t.exception()
                    if exc and not isinstance(exc, asyncio.CancelledError):
                        log.warning(
                            "relay task %s ended with %s: %s",
                            t.get_name(),
                            exc.__class__.__name__,
                            exc,
                        )
        except RealtimeUnavailable:
            raise
        except Exception as exc:
            log.exception(
                "realtime relay failed for call_id=%s: %s",
                self.session.call_id,
                exc,
            )
            self._persist_event(
                "realtime_session_error",
                {"kind": exc.__class__.__name__, "message": str(exc)[:300]},
            )
            raise RealtimeUnavailable(str(exc)) from exc
        finally:
            self._persist_event(
                "realtime_session_closed",
                {
                    "bytes_in": self.session.bytes_in,
                    "bytes_out": self.session.bytes_out,
                    "n_turns": len(self.turns),
                    "turns": self.turns[-10:],
                    "model": self.model,
                    "voice": self.voice,
                    "durable_memory": self.memory_report.as_dict(),
                },
            )

    # ---- protocol helpers --------------------------------------------------

    async def _send_session_config(self, openai_ws) -> None:
        # GA schema exactly per Twilio's official sample:
        #   - session.type = "realtime" (required)
        #   - output_modalities (renamed from modalities)
        #   - audio.input.format = {"type": "audio/pcmu"}  (was input_audio_format)
        #   - audio.output.format = {"type": "audio/pcmu"} (was output_audio_format)
        #   - audio.input.turn_detection (was top-level turn_detection)
        #   - audio.output.voice (was top-level voice)
        cfg = {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "model": self.model,
                "output_modalities": ["audio"],
                "instructions": self.instructions,
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcmu"},
                        # Without this key the model still answers, but
                        # `conversation.item.input_audio_transcription.
                        # completed` never fires, so every call closes
                        # with transcripts=0 and the conversation report
                        # records what WE said and nothing the caller
                        # said. Observed live 2026-08-05: a 4-turn call
                        # whose stored turns all had `"transcript": ""`.
                        #
                        # Deliberately NO `language` key. Whisper takes it as
                        # an instruction rather than a preference: given `en`
                        # it decodes whatever arrives AS English and returns
                        # the nearest English-sounding phrase instead of
                        # declining. Measured live 2026-08-13 — a callee's
                        # "الو" was stored as "bye bye". A greeting recorded
                        # as a farewell, with no sign anything was uncertain.
                        #
                        # The pin was never compatible with this product:
                        # `_with_language_directive`, in this same payload,
                        # tells the model "If the person answers in a
                        # different language, switch to theirs". The agent is
                        # multilingual by design and only the transcription
                        # was pinned, so the two halves of one config
                        # contradicted each other.
                        #
                        # Auto-detection is less certain on short 8 kHz
                        # utterances, and that is the right way round: "we are
                        # not sure what was said" is recoverable by listening
                        # again; "we wrote down different words" is not,
                        # because nobody knows to go back and check. These
                        # transcripts are read in medical practices.
                        #
                        # `_short_code` is kept — it is the correct BCP-47 →
                        # ISO-639-1 mapping and the right helper if a
                        # deployment ever pins this again deliberately.
                        "transcription": {
                            "model": os.getenv("OPENAI_REALTIME_TRANSCRIBE_MODEL", "whisper-1"),
                        },
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "prefix_padding_ms": 300,
                            "silence_duration_ms": SERVER_VAD_SILENCE_DURATION_MS,
                            "create_response": True,
                            "interrupt_response": True,
                        },
                    },
                    "output": {
                        "format": {"type": "audio/pcmu"},
                        "voice": self.voice,
                    },
                },
            },
        }
        await openai_ws.send(json.dumps(cfg))
        self._session_configured_at = time.monotonic()

    async def _opening_greeting(self, openai_ws) -> None:
        """Inject the placement message once Twilio's audio path is live.

        Waits for ``session.stream_started`` (set by the bridge on
        Twilio's ``start`` frame). Without this, audio comes back before
        ``stream_sid`` is known and ``_forward_audio_delta`` drops it.
        """
        evt = getattr(self.session, "stream_started", None)
        if isinstance(evt, asyncio.Event):
            try:
                await asyncio.wait_for(evt.wait(), timeout=STREAM_START_TIMEOUT_SECONDS)
            except TimeoutError:
                return
        # Ask the model to GENERATE a natural greeting itself, rather than
        # injecting the placement message as a user input (which makes the
        # AI think the caller said that text first and respond to it
        # literally — sounds like a scripted call).
        try:
            await openai_ws.send(
                json.dumps(
                    {
                        "type": "response.create",
                        "response": {
                            "instructions": (
                                "Open the call by speaking this opening message "
                                "VERBATIM, in the language it is written in. "
                                "Do not paraphrase, shorten, or add words. "
                                "Pronounce 'Youtab' as 'YOO-tab'. "
                                "After speaking the opening, PAUSE and wait for "
                                "the caller's reply.\n\n"
                                f"OPENING (speak verbatim, then pause):\n"
                                f"{self.opening_message}"
                            ),
                        },
                    }
                )
            )
        except Exception as exc:
            log.info("opening-greeting send failed: %s", exc)

    async def _silence_watcher(self) -> None:
        """Close the relay when neither side has spoken for too long.

        The relay has no natural end: the OpenAI session stays open until
        someone closes it, and the end_call tool was reverted (d83774a),
        so a call whose conversation is over would hang forever. When no
        audio has flowed in either direction for ``_max_silence_seconds``
        we return; ``run()`` treats this like any other finished forwarder
        and tears the session down, which lets the bridge close the
        WebSocket and Twilio hang up the call.
        """
        while True:
            await asyncio.sleep(1.0)
            elapsed = time.monotonic() - self._last_audio_at
            if elapsed >= self._max_silence_seconds:
                log.info(
                    "realtime call_id=%s silence exceeded %.0fs — closing relay",
                    self.session.call_id,
                    self._max_silence_seconds,
                )
                self._persist_event(
                    "realtime_silence_close",
                    {"silence_seconds": self._max_silence_seconds},
                )
                return

    async def _forward_twilio_audio(
        self,
        audio_iter: AsyncIterator[AudioChunk],
        openai_ws,
    ) -> None:
        async for chunk in audio_iter:
            self.session.bytes_in += len(chunk.data)
            self._last_audio_at = time.monotonic()
            try:
                await openai_ws.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(chunk.data).decode("ascii"),
                        }
                    )
                )
            except Exception as exc:
                log.info(
                    "openai send failed for call_id=%s: %s",
                    self.session.call_id,
                    exc,
                )
                return

    async def _forward_openai_events(self, openai_ws) -> None:
        async for raw in openai_ws:
            try:
                evt = json.loads(raw)
            except json.JSONDecodeError:
                continue
            kind = evt.get("type", "")

            if kind == "response.output_audio.delta":
                await self._forward_audio_delta(evt.get("delta", ""))

            elif kind == "input_audio_buffer.speech_started":
                await self._send_twilio_clear()

            elif kind == "input_audio_buffer.speech_stopped":
                self._speech_stopped_at = time.monotonic()
                self._first_audio_latency_ms = None

            elif kind == "conversation.item.input_audio_transcription.completed":
                text = (evt.get("transcript") or "").strip()
                if text:
                    self._current_user_text.append(text)

            elif kind == "response.output_audio_transcript.delta":
                delta = evt.get("delta") or ""
                if delta:
                    self._current_assistant_text.append(delta)

            elif kind == "response.done":
                user = " ".join(self._current_user_text).strip()
                assistant = "".join(self._current_assistant_text).strip()
                self._current_user_text.clear()
                self._current_assistant_text.clear()
                if user or assistant:
                    memory_report = await self._remember_realtime_turn(
                        user=user,
                        assistant=assistant,
                    )
                    self._memory_reports.append(memory_report)
                    turn = {
                        "transcript": user,
                        "response": assistant,
                        "duration_ms": self._first_audio_latency_ms or 0,
                        "durable_memory": memory_report.as_dict(),
                    }
                    self.turns.append(turn)
                    # Persisted HERE, the moment the turn completes — not once
                    # at close.
                    #
                    # `self.turns` used to reach the database exactly once, in
                    # the closing event. A call that ended any other way — the
                    # callee hanging up mid-sentence, the network cutting, the
                    # relay dying — lost every word that had been said, and the
                    # report showed an empty transcript for a conversation that
                    # really happened.
                    #
                    # `_persist_event` opens its own session, commits, closes,
                    # and logs rather than raises. That is the established
                    # shape in this file and it is the right one here: a
                    # transcript row that cannot be written is bad, and
                    # dropping a live phone call over it is worse. The closing
                    # event still carries the full set, so these rows are a
                    # floor under the transcript, never its only copy.
                    self._persist_event(
                        "transcript_turn",
                        {"index": len(self.turns) - 1, **turn},
                    )
                self._speech_stopped_at = None
                self._first_audio_latency_ms = None

            elif kind == "error":
                # Persist FULL error envelope so post-mortems are
                # one SQL query instead of a log search.
                err = evt.get("error", {}) or {}
                log.warning(
                    "openai realtime error call_id=%s type=%s code=%s param=%s msg=%s",
                    self.session.call_id,
                    err.get("type"),
                    err.get("code"),
                    err.get("param"),
                    err.get("message"),
                )
                self._persist_event(
                    "realtime_api_error",
                    {
                        "error_type": err.get("type"),
                        "error_code": err.get("code"),
                        "error_param": err.get("param"),
                        "error_message": err.get("message"),
                        "event_id": evt.get("event_id"),
                        "model": self.model,
                        "voice": self.voice,
                    },
                )

    async def _forward_audio_delta(self, payload_b64: str) -> None:
        if not payload_b64 or self.session.stream_sid is None:
            return
        if not self._first_session_audio_emitted and self._session_configured_at is not None:
            self._first_session_audio_emitted = True
            self._persist_event(
                "realtime_first_audio_latency",
                {
                    "session_to_first_audio_ms": max(
                        0, int((time.monotonic() - self._session_configured_at) * 1000)
                    ),
                    "model": self.model,
                    "agent": self.agent_name,
                },
            )
        if self._speech_stopped_at is not None and self._first_audio_latency_ms is None:
            self._first_audio_latency_ms = max(
                0, int((time.monotonic() - self._speech_stopped_at) * 1000)
            )
            self._persist_event(
                "realtime_turn_latency",
                {
                    "speech_to_first_audio_ms": self._first_audio_latency_ms,
                    "model": self.model,
                    "agent": self.agent_name,
                },
            )
        self.session.bytes_out += (len(payload_b64) * 3) // 4
        self._last_audio_at = time.monotonic()
        envelope = {
            "event": "media",
            "streamSid": self.session.stream_sid,
            "media": {"payload": payload_b64},
        }
        try:
            await self.twilio_ws.send_text(json.dumps(envelope))
        except Exception as exc:
            log.info(
                "twilio send failed for call_id=%s: %s",
                self.session.call_id,
                exc,
            )

    async def _send_twilio_clear(self) -> None:
        if self.session.stream_sid is None:
            return
        try:  # noqa: SIM105
            await self.twilio_ws.send_text(
                json.dumps(
                    {
                        "event": "clear",
                        "streamSid": self.session.stream_sid,
                    }
                )
            )
        except Exception:  # noqa: S110
            pass

    # ---- persistence -------------------------------------------------------

    def _persist_event(self, kind: str, payload: dict[str, Any]) -> None:
        db = SessionLocal()
        try:
            db.add(
                VoiceCallEvent(
                    call_id=self.session.call_id,
                    tenant_id=self.session.tenant_id,
                    kind=kind,
                    payload=payload,
                )
            )
            db.commit()
        except Exception as exc:
            log.warning("realtime event write (%s) failed: %s", kind, exc)
        finally:
            db.close()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _import_ws_connect():
    """Import the right ``websockets.connect`` regardless of library version."""
    try:
        from websockets.asyncio.client import connect as ws_connect

        return ws_connect
    except ImportError:
        pass
    try:
        from websockets.client import connect as ws_connect  # type: ignore[no-redef]

        return ws_connect
    except ImportError as exc:
        raise RealtimeUnavailable(
            "websockets package not installed — add `websockets` to requirements.txt"
        ) from exc
