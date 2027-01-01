"""Recording-consent prompts + parser.

Every outbound call MUST ask the other party whether they consent to
recording before the conversation begins. This module owns:

- Localised consent prompts (PRIMARY tier languages: en, fa, nl).
  Other supported languages fall back to English.
- A robust parser that maps Twilio's Gather response (DTMF + speech) to
  one of: ``granted``, ``denied``, ``ambiguous``.

Conservative defaults: silence, timeout, or unparseable speech is
``denied``. Recording cannot happen without an affirmative signal.
"""
from __future__ import annotations

from typing import Any


# ---- Localised prompts ----------------------------------------------------
#
# Each entry is a (heading, instructions) pair so callers can compose them
# into a TwiML <Say>. Keep prompts < 60 seconds when read aloud.

CONSENT_PROMPTS: dict[str, str] = {
    "en-US": (
        "This call may be recorded so the caller can review the conversation later. "
        "If you agree, please press 1 or say yes. "
        "If you do not agree, please press 2 or say no. "
        "If you do not respond, the call will continue without recording."
    ),
    "fa-IR": (
        "این تماس ممکن است ضبط شود تا تماس‌گیرنده بعداً بتواند گفتگو را مرور کند. "
        "اگر موافقید لطفاً عدد یک را بگویید یا کلید یک را فشار دهید. "
        "اگر مخالفید لطفاً نه بگویید یا کلید دو را فشار دهید. "
        "در صورت عدم پاسخ، تماس بدون ضبط ادامه خواهد یافت."
    ),
    "nl-NL": (
        "Dit gesprek kan worden opgenomen zodat de beller het gesprek later kan terugluisteren. "
        "Als u akkoord gaat, druk op 1 of zeg ja. "
        "Als u niet akkoord gaat, druk op 2 of zeg nee. "
        "Als u niet reageert, gaat het gesprek door zonder opname."
    ),
}

DEFAULT_CONSENT_PROMPT = CONSENT_PROMPTS["en-US"]


def consent_prompt_for(language: str | None) -> str:
    """Return the consent prompt in the caller's language, or English.

    Accepts BCP 47 codes; supported-tier languages fall back to English
    until they get a locale-specific translation.
    """
    if not language:
        return DEFAULT_CONSENT_PROMPT
    return CONSENT_PROMPTS.get(language, DEFAULT_CONSENT_PROMPT)


# ---- Parser --------------------------------------------------------------


_AFFIRMATIVE_TOKENS: tuple[str, ...] = (
    "yes", "yeah", "yep", "yup", "agree", "okay", "ok", "sure", "consent",
    # PRIMARY-tier translations:
    "ja", "jawel",                   # Dutch
    "بله", "بلی", "آره", "اره",         # Persian (incl. colloquial)
)

_NEGATIVE_TOKENS: tuple[str, ...] = (
    "no", "nope", "nah", "decline", "refuse", "don't", "do not", "stop",
    # Dutch:
    "nee", "niet",
    # Persian:
    "نه", "خیر", "نخیر",
)


def parse_consent_response(params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Parse Twilio's Gather webhook params into a consent state.

    Returns ``(state, raw)`` where ``state`` is one of:

    - ``granted``   — DTMF 1 *or* speech contained an affirmative token.
    - ``denied``    — DTMF 2 *or* speech contained a negative token.
    - ``ambiguous`` — neither of the above; treated as denied for billing
                      and recording purposes, but kept distinct in
                      ``recording_consent`` so the dashboard can flag for
                      operator review.

    The raw dict is preserved verbatim into ``voice_calls.consent_response_raw``.
    """
    digits = (params.get("Digits") or "").strip()
    speech = (params.get("SpeechResult") or "").strip().lower()
    confidence_raw = params.get("Confidence")
    try:
        confidence = float(confidence_raw) if confidence_raw is not None else None
    except (TypeError, ValueError):
        confidence = None

    raw: dict[str, Any] = {
        "Digits": digits,
        "SpeechResult": params.get("SpeechResult"),
        "Confidence": confidence,
    }

    # DTMF takes priority — explicit and unambiguous.
    if digits == "1":
        return "granted", raw
    if digits == "2":
        return "denied", raw

    if speech:
        if any(token in speech for token in _AFFIRMATIVE_TOKENS):
            return "granted", raw
        if any(token in speech for token in _NEGATIVE_TOKENS):
            return "denied", raw

    return "ambiguous", raw
