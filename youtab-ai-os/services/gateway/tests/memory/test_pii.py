"""Unit tests for the regex-based PII detector.

The Presidio-based detector is exercised in integration tests behind a
``presidio`` marker; the regex baseline must always be green.
"""

from __future__ import annotations

from app.memory.pii import RegexPIIDetector, redact
from app.memory.types import RedactionState


def test_email_detected():
    d = RegexPIIDetector()
    findings = d.detect("contact me at eiman.ghazaei@example.com please")
    kinds = [f.kind for f in findings]
    assert "email" in kinds


def test_phone_detected():
    d = RegexPIIDetector()
    findings = d.detect("My number is +31 6 12345678 — call any time.")
    kinds = [f.kind for f in findings]
    assert "phone" in kinds


def test_credit_card_luhn_validates():
    d = RegexPIIDetector()
    # Visa test number — passes Luhn.
    findings = d.detect("card 4111 1111 1111 1111 expiring next year")
    kinds = [f.kind for f in findings]
    assert "credit_card" in kinds


def test_credit_card_non_luhn_rejected():
    d = RegexPIIDetector()
    findings = d.detect("not a card 1234 5678 9012 3456")
    kinds = [f.kind for f in findings]
    assert "credit_card" not in kinds


def test_redact_replaces_findings_with_placeholder():
    d = RegexPIIDetector()
    text = "Contact eiman.ghazaei@example.com from +31612345678"
    findings = d.detect(text)
    redacted, state, flags = redact(text, findings)
    assert state is RedactionState.PARTIAL
    assert "[REDACTED:email]" in redacted
    assert "[REDACTED:phone]" in redacted
    assert "email" in flags
    assert "phone" in flags


def test_redact_no_findings_keeps_text():
    redacted, state, flags = redact("nothing sensitive here", [])
    assert state is RedactionState.NONE
    assert flags == []
    assert redacted == "nothing sensitive here"
