"""Text-to-speech provider registry + the ``echo`` baseline.

Real providers (ElevenLabs, Cartesia, OpenAI Realtime Voice) land in
Phase 4.3 and plug in via the same Protocol.

The ``echo`` provider returns a short pre-baked silence buffer so the
bridge's outbound media path can be exercised end-to-end without
synthesising any actual speech.
"""
from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from app.voice.streaming.base import AudioChunk, StreamSession

if TYPE_CHECKING:
    from app.voice.streaming.base import TTSProvider

log = logging.getLogger(__name__)


class UnknownTTSProvider(KeyError):
    """Raised when TTS_PROVIDER points at an unregistered class."""


_REGISTRY: dict[str, type["TTSProvider"]] = {}


def register_tts_provider(name: str, klass: type["TTSProvider"]) -> None:
    if not name or not name.strip():
        raise ValueError("TTS provider name must be non-empty")
    _REGISTRY[name] = klass


def list_tts_providers() -> list[str]:
    return sorted(_REGISTRY.keys())


def get_tts_provider(name: str | None = None) -> "TTSProvider":
    """Return the configured TTS provider (or the explicit one given)."""
    chosen = name or os.getenv("TTS_PROVIDER") or "echo"
    klass = _REGISTRY.get(chosen)
    if klass is None:
        raise UnknownTTSProvider(
            f"TTS provider {chosen!r} is not registered. "
            f"Available: {sorted(_REGISTRY)}."
        )
    return klass()


# ---------------------------------------------------------------------------
# Echo provider — emits a short silence buffer.
# ---------------------------------------------------------------------------


# 20ms of silence at 8 kHz mulaw is 160 bytes of 0xFF (mulaw silence value).
_MULAW_SILENCE_FRAME = b"\xff" * 160


class EchoTTSProvider:
    """Deterministic TTS for tests + the simulated call path.

    Emits ``frames_per_response`` mulaw-silence frames so the WebSocket
    bridge's outbound path runs end-to-end without touching an external
    TTS API. Phase 4.3 replaces this on the production path with
    ElevenLabs / Cartesia / OpenAI Realtime.
    """

    name = "echo"

    def __init__(self, *, frames_per_response: int = 50) -> None:
        # 50 × 20ms = 1 second of audio per response by default.
        self.frames_per_response = frames_per_response

    async def synthesise(
        self,
        text: str,
        *,
        session: StreamSession,
    ) -> AsyncIterator[AudioChunk]:
        for i in range(self.frames_per_response):
            session.bytes_out += len(_MULAW_SILENCE_FRAME)
            yield AudioChunk(
                data=_MULAW_SILENCE_FRAME,
                sample_rate_hz=8000,
                encoding="mulaw",
                sequence=i,
            )
