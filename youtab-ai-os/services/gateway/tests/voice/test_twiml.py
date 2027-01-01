"""Unit tests for TwiML generation.

The composition is straightforward but security-sensitive — a TwiML
generator that emits arbitrary user input as XML without escaping is an
XML-injection. These tests pin that escaping is correct.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from app.voice.twiml import (
    DEFAULT_MAX_RECORDING_SECONDS,
    hangup_twiml,
    speak_then_record_twiml,
)


def _parse(xml: str) -> ET.Element:
    return ET.fromstring(xml)


def test_twiml_is_well_formed_xml():
    xml = speak_then_record_twiml(message="hello")
    root = _parse(xml)
    assert root.tag == "Response"


def test_twiml_says_the_message_with_default_voice_and_language():
    xml = speak_then_record_twiml(message="hello world")
    root = _parse(xml)
    say = root.find("Say")
    assert say is not None
    assert say.text == "hello world"
    assert say.get("voice") == "alice"
    assert say.get("language") == "en-US"


def test_twiml_includes_record_element_by_default():
    xml = speak_then_record_twiml(message="hi")
    root = _parse(xml)
    rec = root.find("Record")
    assert rec is not None
    assert int(rec.get("maxLength") or 0) == DEFAULT_MAX_RECORDING_SECONDS


def test_twiml_omits_record_when_disabled():
    xml = speak_then_record_twiml(message="hi", record=False)
    root = _parse(xml)
    assert root.find("Record") is None


def test_twiml_escapes_xml_special_chars_in_message():
    """An attacker who controls ``message`` cannot inject TwiML markup."""
    xml = speak_then_record_twiml(message="</Say><Hangup /><Say>pwn")
    root = _parse(xml)
    # Only one Say element, only one Record, no Hangup.
    assert len(root.findall("Say")) == 1
    assert root.find("Hangup") is None
    assert root.find("Say").text == "</Say><Hangup /><Say>pwn"


def test_twiml_callback_urls_escape_correctly():
    """Even a callback URL with an ampersand must produce well-formed XML."""
    xml = speak_then_record_twiml(
        message="hi",
        record_callback_url="https://example.com/cb?a=1&b=2",
    )
    root = _parse(xml)
    rec = root.find("Record")
    assert "&" in (rec.get("recordingStatusCallback") or "")


def test_hangup_twiml_minimal():
    xml = hangup_twiml()
    root = _parse(xml)
    assert root.find("Hangup") is not None
    assert root.find("Say") is None


def test_hangup_twiml_with_reason_says_first():
    xml = hangup_twiml("Goodbye.")
    root = _parse(xml)
    say = root.find("Say")
    assert say is not None and say.text == "Goodbye."
    assert root.find("Hangup") is not None
