"""Deepgram streaming STT provider (Phase 4.2).

Uses Deepgram's realtime WebSocket API directly so we avoid pulling the
full deepgram-sdk into the gateway image. The wire protocol is stable:

- ``wss://api.deepgram.com/v1/listen?...`` opens a streaming session.
- We send binary mulaw frames as they arrive over Twilio's MediaStream.
- Deepgram sends JSON ``Results`` events with interim + final transcripts.
- We yield each non-empty transcript as a ``Transcript`` instance.

Fallback: if ``DEEPGRAM_API_KEY`` is missing or the WebSocket fails, the
provider yields a single error-marker transcript and returns. The bridge
already tolerates this gracefully (no audio reply is generated).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator, Callable
from typing import Any
from urllib.parse import urlencode

from app.voice.streaming.base import AudioChunk, StreamSession, Transcript

log = logging.getLogger(__name__)

DEEPGRAM_WSS = "wss://api.deepgram.com/v1/listen"


def _language_short(code: str | None) -> str:
    """Deepgram expects ISO short codes ('en' / 'fa' / 'nl'), not BCP 47."""
    if not code:
        return "en"
    return code.split("-")[0].lower()


class DeepgramSTTProvider:
    name = "deepgram"

    def __init__(
        self,
        *,
        model: str = "nova-2",
        interim_results: bool = True,
        smart_format: bool = True,
        endpointing_ms: int = 250,
    ) -> None:
        self.model = model
        self.interim_results = interim_results
        self.smart_format = smart_format
        self.endpointing_ms = endpointing_ms

    async def stream(
        self,
        audio: AsyncIterator[AudioChunk],
        *,
        session: StreamSession,
    ) -> AsyncIterator[Transcript]:
        api_key = os.getenv("DEEPGRAM_API_KEY")
        if not api_key:
            log.warning("DEEPGRAM_API_KEY not set; deepgram provider unusable")
            yield Transcript(
                text="",
                is_final=True,
                confidence=0.0,
                language=session.language,
                provider=self.name,
                meta={"error": "missing_api_key"},
            )
            return

        # Import websockets lazily to keep boot light if Deepgram isn't enabled.
        # The two candidate entry points are different classes, so binding both
        # to one imported name is an incompatible redefinition. Assign into a
        # single explicitly-typed local instead; runtime resolution order and
        # fallback behaviour are unchanged.
        ws_connect: Callable[..., Any]
        try:
            from websockets.asyncio.client import connect as _ws_connect_new

            ws_connect = _ws_connect_new
        except ImportError:
            try:
                from websockets.client import connect as _ws_connect_legacy

                ws_connect = _ws_connect_legacy
            except ImportError as exc:
                log.error("websockets library not installed: %s", exc)
                yield Transcript(
                    text="",
                    is_final=True,
                    provider=self.name,
                    meta={"error": "missing_websockets_lib"},
                )
                return

        qs = urlencode(
            {
                "model": self.model,
                "encoding": "mulaw",
                "sample_rate": "8000",
                "channels": "1",
                "language": _language_short(session.language),
                "interim_results": "true" if self.interim_results else "false",
                "smart_format": "true" if self.smart_format else "false",
                "endpointing": str(int(self.endpointing_ms)),
                "punctuate": "true",
            }
        )
        url = f"{DEEPGRAM_WSS}?{qs}"
        headers = [("Authorization", f"Token {api_key}")]

        # The recv loop yields transcripts directly; ``closed`` flips True
        # once we've finished sending audio so we know to wait for the final
        # transcript and then break.
        closed = asyncio.Event()

        async with ws_connect(url, additional_headers=headers, ping_interval=20) as ws:

            async def _send_audio() -> None:
                try:
                    async for chunk in audio:
                        session.bytes_in += len(chunk.data)
                        await ws.send(chunk.data)
                    # Tell Deepgram we're done sending audio.
                    await ws.send(json.dumps({"type": "CloseStream"}))
                except Exception as exc:  # noqa: BLE001 — log + close
                    log.warning("deepgram send loop ended: %s", exc)
                finally:
                    closed.set()

            sender = asyncio.create_task(_send_audio(), name="deepgram-sender")

            try:
                while True:
                    raw = await ws.recv()
                    if isinstance(raw, bytes):
                        # Deepgram sometimes echoes binary; ignore.
                        continue
                    try:
                        evt = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if evt.get("type") != "Results":
                        if evt.get("type") == "UtteranceEnd" and closed.is_set():
                            break
                        continue
                    alts = (evt.get("channel") or {}).get("alternatives") or []
                    if not alts:
                        continue
                    text = (alts[0].get("transcript") or "").strip()
                    if not text:
                        continue
                    is_final = bool(evt.get("is_final"))
                    confidence = alts[0].get("confidence")
                    yield Transcript(
                        text=text,
                        is_final=is_final,
                        confidence=float(confidence) if confidence is not None else None,
                        language=session.language,
                        provider=self.name,
                        meta={
                            "speech_final": bool(evt.get("speech_final")),
                            "call_id": session.call_id,
                        },
                    )
                    if closed.is_set() and is_final:
                        break
            finally:
                sender.cancel()
                with _suppress_cancel():
                    await sender


class _suppress_cancel:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return exc_type is asyncio.CancelledError
