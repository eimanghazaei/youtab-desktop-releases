"""Conversation engine — drives the realtime voice loop.

What the engine owns
--------------------
1. **State machine.** The conversation is a small FSM:
   ``INIT → LISTENING → THINKING → SPEAKING → LISTENING (loop)``
   with two important deviations: ``LISTENING → INTERRUPTED`` (callee starts
   talking while TTS is playing — TTS is cancelled, control returns to
   LISTENING) and ``* → CLOSED`` (either side hangs up).
2. **Turn dispatch.** Every final transcript becomes one "turn": recall
   relevant memory, run the agent strategy, truthfully report the durable
   Memory disposition, then synthesise via TTS.
3. **Interruption handling.** A *partial* transcript while we're SPEAKING
   means the callee is talking over us — cancel the in-flight TTS task,
   flip to LISTENING. (We deliberately use the partial signal, not the
   final, so we stop quickly.)
4. **Silence handling.** If neither side speaks for ``max_silence_seconds``
   the engine emits one polite prompt; on second silence it closes the
   stream so the underlying call can hang up.
5. **Memory boundary.** Recall stays in-loop through the Brain. Durable writes
   require a distinct server-resolved long-term-Memory grant; recording consent
   does not supply it. Each effect revalidates the current grant and reports the
   actual persisted, refused, partial, or not-attempted disposition.
6. **Budget enforcement** rides on the agent runtime's ``BudgetTracker``;
   one ``BudgetExceeded`` ends the call with a graceful "we have to wrap
   up" message rather than dropping mid-turn.

What the engine does NOT own
----------------------------
- The WebSocket transport (the bridge does).
- STT/TTS provider selection (the registry does).
- The agent's reasoning strategy (the agent runtime does).

The engine is the *coordinator*. Each collaborator is replaceable.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.brain.surfaces.contracts import SurfaceScope
from app.voice.memory_boundary import VoiceMemoryReport
from app.voice.streaming.base import (
    AudioChunk,
    StreamSession,
    STTProvider,
    Transcript,
    TTSProvider,
)
from app.voice.streaming.brain_turn import VoiceBrainTurnResult, run_voice_brain_turn
from fastapi import WebSocket

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State + outcome
# ---------------------------------------------------------------------------


class EngineState(str, Enum):
    INIT = "init"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    CLOSED = "closed"


@dataclass(slots=True)
class TurnRecord:
    """One round-trip of the conversation, for audit + post-call reports."""

    transcript: str
    response: str
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    recalled_ids: list[str] = field(default_factory=list)
    error: str | None = None
    durable_memory: VoiceMemoryReport | None = None


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------


class ConversationEngine:
    """One instance per active call.

    The bridge creates the engine, hands it the inbound-audio iterator,
    and calls :meth:`run`. The engine drives the rest until either side
    closes the connection.
    """

    POLITE_NUDGE_TEMPLATE = "Are you still there? I'll wait a moment, then end the call."
    BUDGET_EXCEEDED_REPLY = (
        "I'm reaching the limits of this conversation. Thank you for the chat; "
        "I'll end the call now."
    )
    GENERIC_ERROR_REPLY = (
        "I'm sorry, I'm having trouble responding right now. Could you say that again?"
    )

    def __init__(
        self,
        *,
        session: StreamSession,
        websocket: WebSocket,
        stt: STTProvider,
        tts: TTSProvider,
        agent_name: str = "planner",
        max_silence_seconds: float = 10.0,
        max_silence_nudges: int = 1,
        opening_message: str | None = None,
    ) -> None:
        self.session = session
        self.websocket = websocket
        self.stt = stt
        self.tts = tts
        self.agent_name = agent_name
        self.max_silence_seconds = max_silence_seconds
        self.max_silence_nudges = max_silence_nudges
        # Phase 4.5: spoken once at the start of bypass-mode calls so the
        # callee isn't greeted by silence. None on consent-prompt calls
        # (the prompt itself opens the conversation).
        self.opening_message = opening_message

        self.state: EngineState = EngineState.INIT
        self.turns: list[TurnRecord] = []
        #: The last voice turn's Brain result (ADR-0044) — recall/latency/outcome.
        self._last_brain: VoiceBrainTurnResult | None = None
        self._tts_task: asyncio.Task | None = None
        self._silence_nudges_used: int = 0
        self._last_audio_at: float = time.monotonic()
        self._closing = asyncio.Event()

    # ----- public driver ----------------------------------------------------

    async def run(self, audio_iter: AsyncIterator[AudioChunk]) -> None:
        """Pump audio into STT and let transcripts drive turn dispatch."""
        wrapped = self._wrap_audio(audio_iter)
        stt_task = asyncio.create_task(self._consume_stt(wrapped), name="engine-stt")
        silence_task = asyncio.create_task(self._silence_watcher(), name="engine-silence")
        greeting_task: asyncio.Task | None = None
        if self.opening_message and self.opening_message.strip():
            greeting_task = asyncio.create_task(self._opening_greeting(), name="engine-greeting")
        try:
            await stt_task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            log.exception("conversation engine crashed: %s", exc)
        finally:
            self._closing.set()
            silence_task.cancel()
            with _swallow_cancel():
                await silence_task
            if greeting_task is not None and not greeting_task.done():
                greeting_task.cancel()
                with _swallow_cancel():
                    await greeting_task
            await self._cancel_tts()
            self.state = EngineState.CLOSED

    async def _opening_greeting(self) -> None:
        """Speak the placement-time ``message`` as soon as Twilio's stream is up.

        Waits up to 8 seconds for the stream-start handshake — Twilio
        usually fires ``start`` within ~50 ms of opening the WebSocket.
        If the callee starts talking first we abort the greeting (their
        speech transitions the state to LISTENING/THINKING via the STT
        consumer; we don't want to talk over them)."""
        if not isinstance(self.session.stream_started, asyncio.Event):
            return
        try:
            await asyncio.wait_for(self.session.stream_started.wait(), timeout=8.0)
        except TimeoutError:
            log.warning(
                "engine call_id=%s opening greeting timed out waiting for stream-start",
                self.session.call_id,
            )
            return
        if self.state not in (EngineState.INIT, EngineState.LISTENING):
            # The callee already said something; don't talk over them.
            return
        await self._speak(self.opening_message or "", reason="opening_greeting")

    # ----- audio plumbing ---------------------------------------------------

    async def _wrap_audio(self, audio_iter: AsyncIterator[AudioChunk]) -> AsyncIterator[AudioChunk]:
        async for chunk in audio_iter:
            self._last_audio_at = time.monotonic()
            if self.state is EngineState.INIT:
                self.state = EngineState.LISTENING
            yield chunk

    # ----- STT consumer (the central driver) --------------------------------

    async def _consume_stt(self, audio_iter: AsyncIterator[AudioChunk]) -> None:
        async for transcript in self.stt.stream(audio_iter, session=self.session):
            # Phase 6.7.2.5 — honour the closing signal between iterations.
            # When _handle_turn catches _BudgetExhaustion (budget kill-switch
            # path, lines 261-270 pre-fix), it speaks the budget-exhausted
            # reply, marks the turn, sets self._closing, and returns. Without
            # this check, the STT consumer would happily fetch the next
            # transcript and dispatch another turn — defeating the kill-
            # switch as a cost-control primitive (real bug caught by the
            # 2026-05-23 maxfail-disabled survey via
            # test_engine_handles_agent_budget_kill_switch).
            # Also catches closure signaled from _silence_watcher (line 241)
            # or any future external close source — symmetric with the
            # while-not-closing pattern at line 229.
            if self._closing.is_set():
                log.info(
                    "engine call_id=%s STT consumer stopping — closing signal set",
                    self.session.call_id,
                )
                break
            if not transcript.text.strip():
                continue
            if not transcript.is_final:
                # Possible interruption mid-speech.
                if self.state is EngineState.SPEAKING:
                    log.info(
                        "engine call_id=%s INTERRUPTED by partial transcript",
                        self.session.call_id,
                    )
                    self.state = EngineState.INTERRUPTED
                    await self._cancel_tts()
                    self.state = EngineState.LISTENING
                continue
            await self._handle_turn(transcript)

    # ----- silence watcher --------------------------------------------------

    async def _silence_watcher(self) -> None:
        try:
            while not self._closing.is_set():
                await asyncio.sleep(1.0)
                if self.state in {EngineState.THINKING, EngineState.SPEAKING}:
                    continue
                elapsed = time.monotonic() - self._last_audio_at
                if elapsed < self.max_silence_seconds:
                    continue
                if self._silence_nudges_used >= self.max_silence_nudges:
                    log.info(
                        "engine call_id=%s silence exhausted — closing",
                        self.session.call_id,
                    )
                    self._closing.set()
                    return
                self._silence_nudges_used += 1
                self._last_audio_at = time.monotonic()
                await self._speak(self.POLITE_NUDGE_TEMPLATE, reason="silence_nudge")
        except asyncio.CancelledError:
            return

    # ----- turn dispatch ----------------------------------------------------

    async def _handle_turn(self, transcript: Transcript) -> None:
        self.state = EngineState.THINKING
        turn = TurnRecord(transcript=transcript.text, response="")
        self.turns.append(turn)

        # One cognitive turn on the ONE Simorgh Brain (ADR-0044), on the voice
        # surface. The Brain recalls the caller's owner-scoped memory BEFORE the
        # reply is reasoned — cross-surface, so what the caller told Chat or an
        # Agent is already in front of the call — routes the engine choice, and
        # records the terminal outcome through the one Brain. The transcript is untrusted, and recalled memory is
        # handed to the reasoner as untrusted reference. This replaces the
        # engine's own ``_remember_segment`` writes, which were a second,
        # unscoped memory path beside the Brain.
        from app.memory.bus import get_memory_bus  # local: honour a test's bus patch

        async def _reason(_recalled_reference: list[dict]) -> tuple[str, list[str]]:
            # Task execution stays SEPARATE while sharing Brain state: the
            # phone-call agent reasons the reply with its own budget and
            # autonomy. Its own memory write is suppressed (persist_memory=False)
            # so no parallel writer can bypass the Voice Memory boundary.
            return await self._dispatch_agent(transcript.text)

        try:
            brain_out = await run_voice_brain_turn(
                bus=get_memory_bus(),
                scope=self._surface_scope(),
                call_id=self.session.call_id,
                turn_index=len(self.turns) - 1,
                utterance=transcript.text,
                language=self.session.language,
                reason=_reason,
                persist_memory=True,
                memory_boundary=self.session.memory_boundary,
            )
            self._last_brain = brain_out
            durable_memory = getattr(brain_out, "durable_memory", None)
            if durable_memory is None:
                # Compatibility seams and test doubles do not all carry the
                # typed report yet. Re-resolve rather than trusting a claimed
                # Brain write; an unauthorized synthetic success must fail.
                durable_memory = (
                    self.session.memory_boundary.resolve_current().report_brain_outcome(
                        brain_out.brain
                    )
                )
            turn.durable_memory = durable_memory
            response_text = brain_out.response
            recalled_ids = brain_out.recalled_ids
        except _BudgetExhaustion as exc:
            turn.error = "budget_exhausted"
            log.warning("engine call_id=%s budget exhausted: %s", self.session.call_id, exc)
            await self._speak(self.BUDGET_EXCEEDED_REPLY, reason="budget")
            turn.response = self.BUDGET_EXCEEDED_REPLY
            turn.finished_at = time.monotonic()
            self._closing.set()
            return
        except _AgentAdmissionRefused as exc:
            turn.error = "agent_admission_refused"
            log.warning(
                "engine call_id=%s Agent admission refused: %s",
                self.session.call_id,
                exc,
            )
            turn.response = self.GENERIC_ERROR_REPLY
            await self._speak(self.GENERIC_ERROR_REPLY, reason="admission_refused")
            turn.finished_at = time.monotonic()
            return
        except Exception as exc:
            turn.error = exc.__class__.__name__
            log.exception("engine call_id=%s agent dispatch failed", self.session.call_id)
            turn.response = self.GENERIC_ERROR_REPLY
            await self._speak(self.GENERIC_ERROR_REPLY, reason="dispatch_error")
            turn.finished_at = time.monotonic()
            return

        turn.response = response_text
        turn.recalled_ids = recalled_ids
        await self._speak(response_text, reason="reply")
        turn.finished_at = time.monotonic()

    def _surface_scope(self) -> SurfaceScope:
        """The trusted ``(tenant_id, user_id)`` the call authenticated under.

        The Brain memory namespace is derived from this alone (ADR-0044 ND-09),
        so nothing a caller *says* can move whose memory the turn reads. An
        unauthenticated public caller has no ``user_id``; ``"anonymous"`` is the
        same placeholder :meth:`_dispatch_agent` already uses, so the voice turn
        and the task-execution agent run share one namespace.
        """

        return SurfaceScope.for_authenticated(
            tenant_id=self.session.tenant_id,
            user_id=self.session.user_id or "anonymous",
        )

    async def _dispatch_agent(self, text: str) -> tuple[str, list[str]]:
        """Run the agent's strategy through the existing runtime — task execution.

        Returns ``(response, recalled_ids)``. Raises :class:`_BudgetExhaustion`
        on a budget kill-switch so the engine can land cleanly, and
        :class:`_AgentAdmissionRefused` when the goal did not verify (main's
        fail-closed voice gate), so the call speaks a graceful line rather than an
        unverified answer.

        ``persist_memory=False``: the voice-surface Brain turn
        (:func:`app.voice.streaming.brain_turn.run_voice_brain_turn`) is the
        memory-of-record for this exchange, so the agent run must not *also* write
        the same question and reply — that would land the words twice, once under
        ``surface="agent"`` and once under ``surface="voice"``. The agent keeps
        its autonomy and budget; only WHERE the durable write happens moves.
        """
        from app.agents.runtime import run_agent_async

        result = await run_agent_async(
            agent_name=self.agent_name,
            user_id=self.session.user_id or "anonymous",
            task=text,
            tenant_id=self.session.tenant_id,
            # The call's own language. On a phone call this is not a soft
            # preference: TTS is already synthesising in this language and STT
            # is transcribing in it, so an answer in another one comes out as
            # the wrong voice reading the wrong phonemes.
            language=self.session.language,
            persist_memory=False,
        )
        status = result.get("status", "")
        if status == "kill_switched":
            raise _BudgetExhaustion(result.get("error", {}).get("message", "budget"))
        if status != "completed" or result.get("verified") is not True:
            error = result.get("error") or {}
            raise _AgentAdmissionRefused(error.get("kind") or status or "unverified_result")
        response_text = (result.get("response") or "").strip()
        recalled_ids = [h.get("id", "") for h in (result.get("recalled") or [])]
        if not response_text:
            raise _AgentAdmissionRefused("verified_response_empty")
        return response_text, recalled_ids

    # ----- TTS emission -----------------------------------------------------

    async def _speak(self, text: str, *, reason: str) -> None:
        if not text or not text.strip():
            return
        if self.session.stream_sid is None:
            # Twilio's stream hasn't started yet; skip — the next final
            # transcript path will retry once the stream is up.
            return
        self.state = EngineState.SPEAKING
        self._tts_task = asyncio.create_task(
            self._stream_tts(text, reason=reason),
            name=f"engine-tts-{reason}",
        )
        try:
            await self._tts_task
        except asyncio.CancelledError:
            log.info("engine call_id=%s tts cancelled (reason=%s)", self.session.call_id, reason)
        finally:
            if self.state is EngineState.SPEAKING:
                self.state = EngineState.LISTENING

    async def _stream_tts(self, text: str, *, reason: str) -> None:
        seq = 0
        async for chunk in self.tts.synthesise(text, session=self.session):
            seq += 1
            envelope = {
                "event": "media",
                "streamSid": self.session.stream_sid,
                "media": {"payload": base64.b64encode(chunk.data).decode("ascii")},
            }
            try:
                await self.websocket.send_text(json.dumps(envelope))
            except Exception as exc:
                log.warning("engine call_id=%s tts send failed: %s", self.session.call_id, exc)
                return
        # Send a mark so we know when Twilio's player has finished.
        try:
            await self.websocket.send_text(
                json.dumps(
                    {
                        "event": "mark",
                        "streamSid": self.session.stream_sid,
                        "mark": {"name": f"tts-{reason}-{seq}"},
                    }
                )
            )
        except Exception:
            pass

    async def _cancel_tts(self) -> None:
        if self._tts_task is not None and not self._tts_task.done():
            self._tts_task.cancel()
            with _swallow_cancel():
                await self._tts_task
        self._tts_task = None

    # ----- memory --------------------------------------------------------

    async def _remember_segment(
        self,
        text: str,
        *,
        role: str,
        recalled_ids: list[str] | None = None,
    ) -> VoiceMemoryReport:
        """Compatibility seam that never bypasses the Voice Memory boundary.

        The active turn path writes only through the Brain.  Keeping this old
        helper truthful prevents a future caller from reviving the former
        direct ``MemoryBus`` bypass and treating recording permission as a
        long-term-Memory grant.
        """

        del text, role, recalled_ids
        return self.session.memory_boundary.no_write_report()


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


class _BudgetExhaustion(RuntimeError):
    """Raised by ``_dispatch_agent`` when the per-run budget tracker fires."""


class _AgentAdmissionRefused(RuntimeError):
    """The Agent runtime did not return independently verified completion."""


class _swallow_cancel:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return exc_type is asyncio.CancelledError


def _summarise_turns(turns: list[TurnRecord]) -> dict[str, Any]:
    """Compact summary for the call's post-hoc report.

    Surfaced by the existing ``app.voice.reports.build_report`` once we
    extend it in Phase 4.4.next to include conversation turns. Today the
    report already captures the event timeline; this is the structured
    transcript on top of that.
    """
    return {
        "turns": [
            {
                "transcript": t.transcript,
                "response": t.response,
                "duration_ms": int(((t.finished_at or t.started_at) - t.started_at) * 1000),
                "error": t.error,
                "recalled_count": len(t.recalled_ids),
                "durable_memory": (
                    t.durable_memory.as_dict() if t.durable_memory is not None else None
                ),
            }
            for t in turns
        ],
        "n_turns": len(turns),
    }
