"""Audio-streaming types + the STT / TTS provider protocols.

Audio model
-----------
Twilio's ``<Connect><Stream>`` delivers **mulaw / 8 kHz / mono** in
20 ms frames (160 bytes / frame after base64-decode). STT providers
typically accept that natively or convert internally. TTS providers
return mulaw-or-PCM in their own format; the bridge resamples to mulaw
8 kHz before sending back to Twilio.

We keep the protocols deliberately small. Each provider's "extras" go
into a per-class config dict (set via env in production), never on the
protocol itself.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from app.voice.memory_boundary import VoiceMemoryBoundary, current_voice_memory_boundary


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """A single chunk of audio flowing in either direction."""

    data: bytes
    sample_rate_hz: int = 8000
    encoding: str = "mulaw"  # 'mulaw' | 'linear16' | 'opus'
    sequence: int = 0
    occurred_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class Transcript:
    """A unit of speech-to-text output.

    ``is_final`` distinguishes interim from finalised hypotheses; the
    bridge typically holds back response synthesis until ``is_final``
    to avoid talking over the callee.
    """

    text: str
    is_final: bool = True
    confidence: float | None = None
    language: str | None = None
    occurred_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    provider: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StreamSession:
    """The per-call session state passed between STT, TTS, and the agent
    runtime.

    A new session is created at the moment Twilio opens the WebSocket;
    it's discarded when the WebSocket closes. State that needs to outlive
    the call lives in ``voice_calls`` + ``voice_call_events``.
    """

    call_id: str
    tenant_id: str
    user_id: str | None
    language: str
    voice_id: str
    stream_sid: str | None = None
    account_sid: str | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    bytes_in: int = 0
    bytes_out: int = 0
    transcripts: list[Transcript] = field(default_factory=list)
    # Recording consent is intentionally absent from this decision. A distinct
    # server-owned long-term-Memory grant is re-resolved before every write;
    # Voice keeps recalling/reasoning when that grant is absent or revoked.
    memory_boundary: VoiceMemoryBoundary = field(default_factory=current_voice_memory_boundary)
    # Lazy-initialised: the bridge sets this Event when Twilio fires the
    # ``start`` frame so engines that need to speak first can wait for it
    # without racing the WebSocket handshake.
    stream_started: object | None = None  # actually asyncio.Event when set


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


class STTProvider(Protocol):
    """Speech-to-text streaming.

    The bridge calls ``stream(...)`` with an async iterator of audio
    chunks (as they arrive over the WebSocket) and consumes the
    returned async iterator of ``Transcript`` instances. Implementations
    must yield results promptly; the bridge enforces a hard kill-switch
    after a session-level latency budget per ADR 0003 + Phase 2.1
    budget tracker.
    """

    name: str

    def stream(
        self,
        audio: AsyncIterator[AudioChunk],
        *,
        session: StreamSession,
    ) -> AsyncIterator[Transcript]: ...


class TTSProvider(Protocol):
    """Text-to-speech streaming.

    ``synthesise`` returns an async iterator of audio chunks; the bridge
    pushes them straight onto the Twilio WebSocket as media events.
    Implementations should yield the first chunk within ~200ms of the
    call to keep perceived latency low.
    """

    name: str

    def synthesise(
        self,
        text: str,
        *,
        session: StreamSession,
    ) -> AsyncIterator[AudioChunk]: ...
