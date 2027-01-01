"""Recording-consent parser + prompt localisation tests."""

from __future__ import annotations

from app.voice.consent import (
    CONSENT_PROMPTS,
    DEFAULT_CONSENT_PROMPT,
    consent_prompt_for,
    parse_consent_response,
)


# ---- Prompt localisation -------------------------------------------------


def test_default_prompt_is_english():
    assert "may be recorded" in DEFAULT_CONSENT_PROMPT


def test_primary_languages_have_localised_prompts():
    assert set(CONSENT_PROMPTS.keys()) >= {"en-US", "fa-IR", "nl-NL"}
    # Persian prompt contains Persian text
    assert "ضبط" in CONSENT_PROMPTS["fa-IR"]
    # Dutch prompt contains Dutch text
    assert "opname" in CONSENT_PROMPTS["nl-NL"]


def test_supported_languages_fall_back_to_english():
    # German is in the SUPPORTED tier without a localised prompt yet.
    assert consent_prompt_for("de-DE") == DEFAULT_CONSENT_PROMPT


def test_unknown_language_falls_back_to_english():
    assert consent_prompt_for("xx-XX") == DEFAULT_CONSENT_PROMPT
    assert consent_prompt_for(None) == DEFAULT_CONSENT_PROMPT
    assert consent_prompt_for("") == DEFAULT_CONSENT_PROMPT


# ---- Parser --------------------------------------------------------------


def test_dtmf_one_grants():
    state, raw = parse_consent_response({"Digits": "1"})
    assert state == "granted"
    assert raw["Digits"] == "1"


def test_dtmf_two_denies():
    state, _ = parse_consent_response({"Digits": "2"})
    assert state == "denied"


def test_speech_yes_grants():
    state, _ = parse_consent_response({"SpeechResult": "yes that is fine"})
    assert state == "granted"


def test_speech_no_denies():
    state, _ = parse_consent_response({"SpeechResult": "no thank you"})
    assert state == "denied"


def test_dtmf_takes_priority_over_speech():
    """If both digits and speech come back, DTMF wins — it's explicit."""
    state, _ = parse_consent_response({"Digits": "1", "SpeechResult": "no"})
    assert state == "granted"


def test_persian_yes_grants():
    state, _ = parse_consent_response({"SpeechResult": "بله"})
    assert state == "granted"


def test_persian_no_denies():
    state, _ = parse_consent_response({"SpeechResult": "نه"})
    assert state == "denied"


def test_dutch_no_denies():
    state, _ = parse_consent_response({"SpeechResult": "nee"})
    assert state == "denied"


def test_silence_is_ambiguous_not_granted():
    """The whole point of consent: defaulting to no-recording on silence."""
    state, _ = parse_consent_response({})
    assert state == "ambiguous"


def test_unparseable_speech_is_ambiguous():
    state, _ = parse_consent_response({"SpeechResult": "the weather today"})
    assert state == "ambiguous"


def test_confidence_is_preserved_in_raw_when_provided():
    _state, raw = parse_consent_response({"SpeechResult": "yes", "Confidence": "0.85"})
    assert raw["Confidence"] == 0.85


def test_invalid_confidence_does_not_break_parser():
    state, raw = parse_consent_response({"SpeechResult": "yes", "Confidence": "high"})
    assert state == "granted"
    assert raw["Confidence"] is None
