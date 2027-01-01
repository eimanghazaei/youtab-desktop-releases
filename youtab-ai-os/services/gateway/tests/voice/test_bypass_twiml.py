"""Regression: ensure the bypass-mode TwiML helper actually runs.

A prior version of ``app/voice/webhooks.py`` called
``connect_stream_twiml`` from inside ``_twiml_for_bypassed_call`` without
importing it at module top — every ``consent_bypassed`` call hit a
``NameError`` and Twilio played its generic "we are sorry, an
application error has occurred" voice to the callee.

The bug was invisible to unit-level tests because:
  - ``test_streaming.py`` only exercises ``connect_stream_twiml`` directly.
  - ``test_webhook_signature.py`` never enters the handler body.

This test calls the helper exactly the way the live ``/twiml`` handler
does and asserts a well-formed ``<Connect><Stream>`` response. If a
future refactor removes the import again, this test fails immediately.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from types import SimpleNamespace

import pytest

from app.voice import webhooks


def test_bypass_helper_emits_connect_stream_under_streaming_mode(monkeypatch):
    """STREAMING_MODE=stream must produce a parseable <Connect><Stream>.

    This is the path Twilio executes when a tenant has
    ``consent_mode='bypass'`` + ``STREAMING_MODE=stream``. A NameError
    here means the callee hears Twilio's generic error voice.
    """
    monkeypatch.setenv("STREAMING_MODE", "stream")
    row = SimpleNamespace(id="call-123", provenance={"recording_allowed": False})

    xml = webhooks._twiml_for_bypassed_call(
        row=row,
        message="Hi from Youtab.",
        language="en-US",
        base="https://api.youtab.io",
        qs="call_id=call-123",
    )

    root = ET.fromstring(xml)
    assert root.tag == "Response"
    stream = root.find("Connect/Stream")
    assert stream is not None, "bypass-mode TwiML must contain <Connect><Stream>"
    assert stream.get("url") == "wss://api.youtab.io/v1/voice/stream/call-123"
    # The track-attribute regression from the prior round: must stay None
    # inside <Connect> or Twilio rejects the TwiML.
    assert stream.get("track") is None


def test_bypass_helper_falls_back_to_record_when_not_streaming(monkeypatch):
    monkeypatch.setenv("STREAMING_MODE", "record")
    row = SimpleNamespace(id="call-123", provenance={"recording_allowed": True})

    xml = webhooks._twiml_for_bypassed_call(
        row=row,
        message="Hi from Youtab.",
        language="en-US",
        base="https://api.youtab.io",
        qs="call_id=call-123",
    )

    root = ET.fromstring(xml)
    # Recording path: <Say> + <Record>, no <Connect>.
    assert root.find("Connect") is None
    assert root.find("Say") is not None
    assert root.find("Record") is not None


def test_bypass_helper_falls_back_to_speak_only_when_record_disabled(monkeypatch):
    monkeypatch.setenv("STREAMING_MODE", "record")
    row = SimpleNamespace(id="call-123", provenance={"recording_allowed": False})

    xml = webhooks._twiml_for_bypassed_call(
        row=row,
        message="Hi from Youtab.",
        language="en-US",
        base="https://api.youtab.io",
        qs="call_id=call-123",
    )

    root = ET.fromstring(xml)
    # Speak-only: no <Record>, no <Connect>, just <Say><Hangup>.
    assert root.find("Connect") is None
    assert root.find("Record") is None
    assert root.find("Say") is not None
    assert root.find("Hangup") is not None


def test_webhooks_imports_connect_stream_twiml():
    """Smoke test: a stripped import would have caught the production bug."""
    assert hasattr(webhooks, "connect_stream_twiml"), (
        "webhooks must import connect_stream_twiml — "
        "the bypass-mode <Connect><Stream> path depends on it"
    )
