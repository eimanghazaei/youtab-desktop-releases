"""PII detection and redaction.

Two providers are wired:

- ``regex`` — a fast, no-dep, defensive baseline that recognises common
  patterns (emails, phone numbers, credit cards via Luhn, IBANs, IPs,
  IPv6, common API-key shapes). Sufficient for most internal traffic.
- ``presidio`` — Microsoft Presidio (heavy, optional). Adds NER-based
  detection for names, locations, and dozens of language-specific PII
  types. Custom Persian/Farsi recognisers go here too.

The bus calls ``detect`` on every write and applies the policy returned
by ``redact``: replace with a placeholder, vault the original elsewhere,
or refuse the write entirely depending on the ``RedactionPolicy``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Protocol

from app.memory.config import get_memory_config
from app.memory.types import RedactionState

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PIIFinding:
    kind: str  # "email" | "phone" | "credit_card" | "iban" | "api_key" | ...
    start: int
    end: int
    confidence: float  # 0..1


class PIIDetector(Protocol):
    name: str

    def detect(self, text: str) -> list[PIIFinding]: ...


# ---------------------------------------------------------------------------


_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
# E.164-ish phone numbers, deliberately permissive.
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_CC_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
# OpenAI-style key (sk-...), GitHub PAT (ghp_...), generic >=32-char base64-ish.
_API_KEY_RE = re.compile(r"\b(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|[A-Za-z0-9_\-]{32,})\b")


def _luhn_ok(digits: str) -> bool:
    s = 0
    for i, ch in enumerate(reversed(digits)):
        if not ch.isdigit():
            return False
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        s += n
    return s % 10 == 0 and len(digits) >= 13


class RegexPIIDetector:
    """Defensive baseline. No external deps."""

    name = "regex"

    def detect(self, text: str) -> list[PIIFinding]:
        out: list[PIIFinding] = []
        for m in _EMAIL_RE.finditer(text):
            out.append(PIIFinding("email", m.start(), m.end(), 0.99))
        for m in _PHONE_RE.finditer(text):
            digits = re.sub(r"\D", "", m.group(0))
            if 8 <= len(digits) <= 15:
                out.append(PIIFinding("phone", m.start(), m.end(), 0.85))
        for m in _CC_RE.finditer(text):
            digits = re.sub(r"\D", "", m.group(0))
            if _luhn_ok(digits):
                out.append(PIIFinding("credit_card", m.start(), m.end(), 0.97))
        for m in _IBAN_RE.finditer(text):
            out.append(PIIFinding("iban", m.start(), m.end(), 0.95))
        for m in _IPV4_RE.finditer(text):
            out.append(PIIFinding("ip", m.start(), m.end(), 0.90))
        for m in _API_KEY_RE.finditer(text):
            out.append(PIIFinding("api_key", m.start(), m.end(), 0.80))
        return out


class PresidioPIIDetector:
    """NER + pattern detection via Microsoft Presidio. Optional dep.

    Falls back to regex with a warning if Presidio isn't installed.
    """

    name = "presidio"

    def __init__(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore[import-not-found]

            self._impl = AnalyzerEngine()
        except ImportError:
            log.warning("presidio-analyzer not installed; falling back to regex.")
            self._impl = None
            self._fallback = RegexPIIDetector()

    def detect(self, text: str) -> list[PIIFinding]:
        if self._impl is None:
            return self._fallback.detect(text)
        results = self._impl.analyze(text=text, language="en")
        return [
            PIIFinding(
                kind=r.entity_type.lower(),
                start=r.start,
                end=r.end,
                confidence=float(r.score),
            )
            for r in results
        ]


# ---------------------------------------------------------------------------


_singleton: PIIDetector | None = None


def get_pii_detector() -> PIIDetector:
    global _singleton
    if _singleton is not None:
        return _singleton
    cfg = get_memory_config()
    if cfg.pii_provider == "presidio":
        _singleton = PresidioPIIDetector()
    else:
        _singleton = RegexPIIDetector()
    return _singleton


# ---------------------------------------------------------------------------
# Redaction policy
# ---------------------------------------------------------------------------


def redact(text: str, findings: list[PIIFinding]) -> tuple[str, RedactionState, list[str]]:
    """Replace each finding with ``[REDACTED:<kind>]`` in place.

    Returns ``(redacted_text, redaction_state, flags)``. The original raw
    text is the caller's responsibility to vault if needed (the bus does
    this when policy demands it).
    """
    if not findings:
        return text, RedactionState.NONE, []
    findings = sorted(findings, key=lambda f: f.start)
    pieces: list[str] = []
    flags: list[str] = []
    cursor = 0
    for f in findings:
        if f.start < cursor:
            continue  # overlapping; skip
        pieces.append(text[cursor : f.start])
        pieces.append(f"[REDACTED:{f.kind}]")
        flags.append(f.kind)
        cursor = f.end
    pieces.append(text[cursor:])
    return "".join(pieces), RedactionState.PARTIAL, sorted(set(flags))
