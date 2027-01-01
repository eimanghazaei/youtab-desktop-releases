"""ElevenLabs streaming TTS provider (Phase 4.3).

Uses ElevenLabs' streaming HTTP endpoint with ``output_format=ulaw_8000``
so audio arrives in the exact wire format Twilio expects — no
resampling, no mulaw conversion in our code.

Voice mapping: the platform uses internal voice IDs like
``youtab_warm_female_en``. The provider maps those to real ElevenLabs
voice IDs via :data:`ELEVENLABS_VOICE_MAP`. Operators override per
language with env vars (``ELEVENLABS_VOICE_<LANG>``).

Fallback: if the API key is missing or the request fails, the provider
yields nothing — the bridge moves on without producing audio for that
turn (better than crashing the WebSocket).
"""
from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator

from app.i18n.languages import DEFAULT_LANGUAGE
from app.voice.streaming.base import AudioChunk, StreamSession

log = logging.getLogger(__name__)


# Default voice IDs from ElevenLabs' shared voice library. Operators
# pick their own via env (e.g. ELEVENLABS_VOICE_EN=<id>). These defaults
# are widely-available pre-made voices; replace per locale.
DEFAULT_ELEVENLABS_VOICE_EN = "21m00Tcm4TlvDq8ikWAM"  # "Rachel"
DEFAULT_ELEVENLABS_VOICE_FA = "21m00Tcm4TlvDq8ikWAM"
DEFAULT_ELEVENLABS_VOICE_NL = "21m00Tcm4TlvDq8ikWAM"


def _resolve_voice_id(language: str, internal_voice_id: str | None) -> str:
    """Resolve our internal voice id + language to an ElevenLabs voice id.

    Priority:
    1. Explicit ``ELEVENLABS_VOICE_OVERRIDE`` env (forces all calls).
    2. Per-language env ``ELEVENLABS_VOICE_<LANG2>`` (e.g. ``EN``).
    3. In-code default for the language.
    """
    forced = os.getenv("ELEVENLABS_VOICE_OVERRIDE")
    if forced:
        return forced
    short = (language or DEFAULT_LANGUAGE.code).split("-")[0].upper()
    per_lang = os.getenv(f"ELEVENLABS_VOICE_{short}")
    if per_lang:
        return per_lang
    defaults = {
        "EN": DEFAULT_ELEVENLABS_VOICE_EN,
        "FA": DEFAULT_ELEVENLABS_VOICE_FA,
        "NL": DEFAULT_ELEVENLABS_VOICE_NL,
    }
    return defaults.get(short, DEFAULT_ELEVENLABS_VOICE_EN)


class ElevenLabsTTSProvider:
    name = "elevenlabs"

    # ElevenLabs models: ``eleven_turbo_v2_5`` is the lowest-latency option
    # suitable for phone-call use.
    def __init__(
        self,
        *,
        model_id: str = "eleven_turbo_v2_5",
        output_format: str = "ulaw_8000",
        optimize_streaming_latency: int = 3,
        stability: float = 0.5,
        similarity_boost: float = 0.75,
        chunk_size_bytes: int = 320,  # 40ms of mulaw 8 kHz audio
    ) -> None:
        self.model_id = model_id
        self.output_format = output_format
        self.optimize_streaming_latency = optimize_streaming_latency
        self.stability = stability
        self.similarity_boost = similarity_boost
        self.chunk_size_bytes = chunk_size_bytes

    async def synthesise(
        self,
        text: str,
        *,
        session: StreamSession,
    ) -> AsyncIterator[AudioChunk]:
        api_key = os.getenv("ELEVENLABS_API_KEY")
        if not api_key:
            log.warning("ELEVENLABS_API_KEY not set; elevenlabs provider unusable")
            return
        if not text or not text.strip():
            return

        try:
            import httpx
        except ImportError:
            log.error("httpx not installed; elevenlabs provider unusable")
            return

        voice_id = _resolve_voice_id(session.language, session.voice_id)
        url = (
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"
            f"?output_format={self.output_format}"
            f"&optimize_streaming_latency={self.optimize_streaming_latency}"
        )
        headers = {
            "xi-api-key": api_key,
            "content-type": "application/json",
            "accept": "*/*",
        }
        body = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": {
                "stability": self.stability,
                "similarity_boost": self.similarity_boost,
            },
        }

        seq = 0
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream("POST", url, headers=headers, json=body) as resp:
                    if resp.status_code != 200:
                        try:
                            error_body = await resp.aread()
                        except Exception:  # noqa: BLE001
                            error_body = b""
                        log.warning(
                            "elevenlabs %d for call_id=%s voice=%s: %s",
                            resp.status_code,
                            session.call_id,
                            voice_id,
                            error_body[:200],
                        )
                        return
                    pending = b""
                    async for raw in resp.aiter_bytes():
                        if not raw:
                            continue
                        pending += raw
                        # Chunk into Twilio-sized frames (40ms each).
                        while len(pending) >= self.chunk_size_bytes:
                            frame, pending = (
                                pending[: self.chunk_size_bytes],
                                pending[self.chunk_size_bytes :],
                            )
                            session.bytes_out += len(frame)
                            yield AudioChunk(
                                data=frame,
                                encoding="mulaw",
                                sample_rate_hz=8000,
                                sequence=seq,
                            )
                            seq += 1
                    # Flush any remaining tail bytes as a final partial frame.
                    if pending:
                        session.bytes_out += len(pending)
                        yield AudioChunk(
                            data=pending,
                            encoding="mulaw",
                            sample_rate_hz=8000,
                            sequence=seq,
                        )
        except Exception as exc:  # noqa: BLE001 — never propagate to the bridge
            log.warning("elevenlabs synth failed for call_id=%s: %s", session.call_id, exc)
            return
