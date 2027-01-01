"""Speech-to-text provider registry + the ``echo`` baseline.

The registry is intentionally tiny: name → class, populated at import.
Real providers (Deepgram, Whisper Realtime) land in Phase 4.2 and plug
in via the same Protocol.

The ``echo`` provider produces a synthetic transcript every N audio
frames so the conversation-engine plumbing can be exercised without any
external API key. It's the smoke-test default.
"""
from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from app.voice.streaming.base import AudioChunk, StreamSession, Transcript

if TYPE_CHECKING:
    from app.voice.streaming.base import STTProvider

log = logging.getLogger(__name__)


class UnknownSTTProvider(KeyError):
    """Raised when STT_PROVIDER points at an unregistered class."""


_REGISTRY: dict[str, type["STTProvider"]] = {}


def register_stt_provider(name: str, klass: type["STTProvider"]) -> None:
    if not name or not name.strip():
        raise ValueError("STT provider name must be non-empty")
    _REGISTRY[name] = klass


def list_stt_providers() -> list[str]:
    return sorted(_REGISTRY.keys())


def get_stt_provider(name: str | None = None) -> "STTProvider":
    """Return the configured STT provider (or the explicit one given)."""
    chosen = name or os.getenv("STT_PROVIDER") or "echo"
    klass = _REGISTRY.get(chosen)
    if klass is None:
        raise UnknownSTTProvider(
            f"STT provider {chosen!r} is not registered. "
            f"Available: {sorted(_REGISTRY)}."
        )
    return klass()


# ---------------------------------------------------------------------------
# Echo provider — no external calls.
# ---------------------------------------------------------------------------


class EchoSTTProvider:
    """Deterministic STT for tests + the simulated call path.

    Emits exactly one ``Transcript`` after consuming ``frames_per_utterance``
    audio chunks (default 25 — about 500ms at 20ms/frame). The transcript
    text is a fixed placeholder; downstream code can match on the
    ``provider`` field to recognise echo-mode results and avoid building
    user-facing dashboards around them.
    """

    name = "echo"

    def __init__(self, *, frames_per_utterance: int = 25) -> None:
        self.frames_per_utterance = frames_per_utterance

    async def stream(
        self,
        audio: AsyncIterator[AudioChunk],
        *,
        session: StreamSession,
    ) -> AsyncIterator[Transcript]:
        buffer = 0
        async for chunk in audio:
            session.bytes_in += len(chunk.data)
            buffer += 1
            if buffer >= self.frames_per_utterance:
                buffer = 0
                yield Transcript(
                    text="(echo transcript placeholder)",
                    is_final=True,
                    confidence=1.0,
                    language=session.language,
                    provider=self.name,
                    meta={"call_id": session.call_id, "synthetic": True},
                )
