"""Streaming substrate tests — STT/TTS provider registries + echo providers.

The full WebSocket bridge is exercised in integration; here we lock in
the protocol contracts and the echo-provider behaviour so a regression
to the substrate would be caught before the Twilio bridge is involved.
"""

from __future__ import annotations

import asyncio

import pytest

from app.voice.streaming import (
    AudioChunk,
    DeepgramSTTProvider,
    EchoSTTProvider,
    EchoTTSProvider,
    ElevenLabsTTSProvider,
    StreamSession,
    UnknownSTTProvider,
    UnknownTTSProvider,
    get_stt_provider,
    get_tts_provider,
    list_stt_providers,
    list_tts_providers,
)
from app.voice.streaming.elevenlabs_tts import _resolve_voice_id
from app.voice.twiml import connect_stream_twiml


# ---- registries ----------------------------------------------------------


def test_stt_registry_has_echo():
    assert "echo" in list_stt_providers()


def test_tts_registry_has_echo():
    assert "echo" in list_tts_providers()


def test_get_stt_provider_falls_back_to_echo_when_env_unset(monkeypatch):
    monkeypatch.delenv("STT_PROVIDER", raising=False)
    p = get_stt_provider()
    assert p.name == "echo"


def test_get_tts_provider_falls_back_to_echo_when_env_unset(monkeypatch):
    monkeypatch.delenv("TTS_PROVIDER", raising=False)
    p = get_tts_provider()
    assert p.name == "echo"


def test_get_stt_provider_raises_on_unknown():
    with pytest.raises(UnknownSTTProvider):
        get_stt_provider("nope")


def test_get_tts_provider_raises_on_unknown():
    with pytest.raises(UnknownTTSProvider):
        get_tts_provider("nope")


# ---- echo providers ------------------------------------------------------


def _session() -> StreamSession:
    return StreamSession(
        call_id="c-1",
        tenant_id="t",
        user_id="u",
        language="en-US",
        voice_id="youtab_warm_female_en",
        stream_sid="SM-test",
    )


async def _async_audio(n: int):
    for i in range(n):
        yield AudioChunk(data=b"\xff" * 160, sequence=i)


def test_echo_stt_emits_transcript_after_frames_threshold():
    """The echo provider emits one transcript per ``frames_per_utterance``
    audio frames. We feed 50 frames at the default 25-frame threshold and
    expect 2 transcripts."""
    sess = _session()
    stt = EchoSTTProvider()

    async def _run() -> list:
        out = []
        async for t in stt.stream(_async_audio(50), session=sess):
            out.append(t)
        return out

    transcripts = asyncio.run(_run())
    assert len(transcripts) == 2
    for t in transcripts:
        assert t.is_final is True
        assert t.provider == "echo"
        assert t.language == "en-US"
        assert t.meta["synthetic"] is True


def test_echo_stt_consumes_bytes_into_session():
    """``StreamSession.bytes_in`` increments as audio is processed."""
    sess = _session()
    stt = EchoSTTProvider()

    async def _run() -> None:
        async for _ in stt.stream(_async_audio(30), session=sess):
            pass

    asyncio.run(_run())
    assert sess.bytes_in == 30 * 160


def test_echo_tts_emits_silence_frames_into_session():
    sess = _session()
    tts = EchoTTSProvider(frames_per_response=10)

    async def _run() -> list:
        out = []
        async for chunk in tts.synthesise("hello", session=sess):
            out.append(chunk)
        return out

    chunks = asyncio.run(_run())
    assert len(chunks) == 10
    for c in chunks:
        assert c.encoding == "mulaw"
        assert c.sample_rate_hz == 8000
        assert c.data == b"\xff" * 160
    assert sess.bytes_out == 10 * 160


# ---- TwiML primitive -----------------------------------------------------


def test_connect_stream_twiml_is_well_formed():
    import xml.etree.ElementTree as ET

    xml = connect_stream_twiml(stream_url="wss://api.youtab.io/v1/voice/stream/abc")
    root = ET.fromstring(xml)
    assert root.tag == "Response"
    connect = root.find("Connect")
    assert connect is not None
    stream = connect.find("Stream")
    assert stream is not None
    assert stream.get("url") == "wss://api.youtab.io/v1/voice/stream/abc"
    # No track attribute by default — Twilio rejects <Connect><Stream> with track set.
    assert stream.get("track") is None


def test_connect_stream_twiml_emits_track_when_explicitly_requested():
    """If a caller explicitly passes ``track`` we honour it — used by a
    future ``<Start><Stream>`` helper. Today the production code path
    leaves ``track=None`` because Twilio rejects it inside ``<Connect>``."""
    import xml.etree.ElementTree as ET

    xml = connect_stream_twiml(
        stream_url="wss://api.youtab.io/v1/voice/stream/abc",
        track="both_tracks",
    )
    root = ET.fromstring(xml)
    stream = root.find("Connect/Stream")
    assert stream is not None
    assert stream.get("track") == "both_tracks"


def test_connect_stream_twiml_escapes_url():
    xml = connect_stream_twiml(stream_url='wss://x/cb?a=1&b="<bad>')
    # The escape function turns & into &amp; and " into &quot; etc.
    assert "&amp;" in xml
    assert "&quot;" in xml
    assert "<bad>" not in xml


def test_connect_stream_twiml_emits_action_on_connect():
    """The inbound voicemail flow needs the terminal call status back when the
    agent leg ends, so the ``action`` URL lives on the ``<Connect>`` verb — the
    only callback surface Twilio supports there. ``<Connect>`` has no
    ``statusCallback`` attribute."""
    import xml.etree.ElementTree as ET

    xml = connect_stream_twiml(
        stream_url="wss://api.youtab.io/v1/voice/stream/abc",
        action="https://api.youtab.io/v1/voice/webhooks/twilio/status?call_id=c1",
        method="POST",
    )
    root = ET.fromstring(xml)
    connect = root.find("Connect")
    assert connect is not None
    assert (
        connect.get("action") == "https://api.youtab.io/v1/voice/webhooks/twilio/status?call_id=c1"
    )
    assert connect.get("method") == "POST"
    # statusCallback must NOT leak onto <Connect> (unsupported by Twilio).
    assert connect.get("statusCallback") is None
    stream = connect.find("Stream")
    assert stream is not None
    assert stream.get("statusCallback") is None


# ---- real-provider registries (Phase 4.2 + 4.3) -----------------------


def test_deepgram_provider_is_registered():
    assert "deepgram" in list_stt_providers()


def test_elevenlabs_provider_is_registered():
    assert "elevenlabs" in list_tts_providers()


def test_deepgram_provider_can_be_instantiated_without_creds():
    """The class import + construction must not require an API key.
    Network calls only happen on .stream() — and they fail gracefully."""
    p = DeepgramSTTProvider()
    assert p.name == "deepgram"


def test_elevenlabs_provider_can_be_instantiated_without_creds():
    p = ElevenLabsTTSProvider()
    assert p.name == "elevenlabs"


def test_get_stt_provider_resolves_deepgram_by_env(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "deepgram")
    assert get_stt_provider().name == "deepgram"


def test_get_tts_provider_resolves_elevenlabs_by_env(monkeypatch):
    monkeypatch.setenv("TTS_PROVIDER", "elevenlabs")
    assert get_tts_provider().name == "elevenlabs"


def test_elevenlabs_voice_resolver_falls_back_for_unknown_language():
    # Unknown locale: falls back to the EN default.
    assert _resolve_voice_id("xx-XX", "youtab_warm_female_xx") == "21m00Tcm4TlvDq8ikWAM"


def test_elevenlabs_voice_resolver_honours_per_language_env(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_VOICE_FA", "custom-persian-voice-id")
    assert _resolve_voice_id("fa-IR", None) == "custom-persian-voice-id"


def test_elevenlabs_voice_resolver_global_override_wins(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_VOICE_OVERRIDE", "global-override")
    monkeypatch.setenv("ELEVENLABS_VOICE_EN", "per-en")
    assert _resolve_voice_id("en-US", None) == "global-override"
