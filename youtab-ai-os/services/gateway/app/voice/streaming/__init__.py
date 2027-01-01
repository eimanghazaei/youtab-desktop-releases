"""Realtime voice streaming substrate (Phase 4.1).

This package owns the bidirectional audio path: receiving callee audio
over Twilio's ``<Connect><Stream>`` WebSocket protocol, piping it through
an STT provider, dispatching transcripts to the agent runtime, and
synthesising the agent's reply through a TTS provider that streams back
to the WebSocket.

Public surface
--------------
>>> from app.voice.streaming import (
...     STTProvider, TTSProvider,
...     get_stt_provider, get_tts_provider,
...     register_stt_provider, register_tts_provider,
... )

Phase 4.1 ships *echo* providers (no external API calls) and a working
WebSocket bridge so the end-to-end plumbing is verifiable in CI and on
the simulated path. Phase 4.2 wires Deepgram for STT; Phase 4.3 wires
ElevenLabs / Cartesia / OpenAI Realtime for TTS.
"""
from __future__ import annotations

from app.voice.streaming.base import (
    AudioChunk,
    STTProvider,
    StreamSession,
    Transcript,
    TTSProvider,
)
from app.voice.streaming.deepgram_stt import DeepgramSTTProvider
from app.voice.streaming.elevenlabs_tts import ElevenLabsTTSProvider
from app.voice.streaming.stt import (
    EchoSTTProvider,
    UnknownSTTProvider,
    get_stt_provider,
    list_stt_providers,
    register_stt_provider,
)
from app.voice.streaming.tts import (
    EchoTTSProvider,
    UnknownTTSProvider,
    get_tts_provider,
    list_tts_providers,
    register_tts_provider,
)

# Self-registration on import so the registries are populated on first use.
register_stt_provider("echo", EchoSTTProvider)
register_stt_provider("deepgram", DeepgramSTTProvider)
register_tts_provider("echo", EchoTTSProvider)
register_tts_provider("elevenlabs", ElevenLabsTTSProvider)


__all__ = [
    "AudioChunk",
    "DeepgramSTTProvider",
    "EchoSTTProvider",
    "EchoTTSProvider",
    "ElevenLabsTTSProvider",
    "STTProvider",
    "StreamSession",
    "TTSProvider",
    "Transcript",
    "UnknownSTTProvider",
    "UnknownTTSProvider",
    "get_stt_provider",
    "get_tts_provider",
    "list_stt_providers",
    "list_tts_providers",
    "register_stt_provider",
    "register_tts_provider",
]
