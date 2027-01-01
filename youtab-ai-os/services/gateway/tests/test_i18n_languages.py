"""Language catalog tests."""

from __future__ import annotations

import pytest

from app.i18n import (
    DEFAULT_LANGUAGE,
    PRIMARY_LANGUAGE_CODES,
    SUPPORTED_LANGUAGE_CODES,
    LanguageNotSupported,
    LanguageTier,
    get_language,
    list_languages,
    normalise_language,
)


def test_default_language_is_english():
    assert DEFAULT_LANGUAGE.code == "en-US"


def test_primary_set_is_exactly_en_fa_nl():
    assert set(PRIMARY_LANGUAGE_CODES) == {"en-US", "fa-IR", "nl-NL"}


def test_supported_set_contains_phase31_additions():
    expected = {
        "en-US",
        "fa-IR",
        "nl-NL",
        "de-DE",
        "it-IT",
        "fr-FR",
        "ar-SA",
        "es-ES",
        "zh-CN",
    }
    assert set(SUPPORTED_LANGUAGE_CODES) == expected


def test_normalise_handles_aliases_case_insensitively():
    # Short forms.
    assert normalise_language("en").code == "en-US"
    assert normalise_language("fa").code == "fa-IR"
    assert normalise_language("nl").code == "nl-NL"
    # Mixed case + extra whitespace.
    assert normalise_language("  fa-ir ").code == "fa-IR"
    # Endonym-ish aliases.
    assert normalise_language("español").code == "es-ES"


def test_normalise_returns_default_on_empty_or_none():
    assert normalise_language(None) is DEFAULT_LANGUAGE
    assert normalise_language("") is DEFAULT_LANGUAGE


def test_normalise_rejects_unknown_codes():
    with pytest.raises(LanguageNotSupported):
        normalise_language("xx-XX")


def test_get_language_is_alias_aware_and_returns_none_for_unknown():
    assert get_language("zh-Hans").code == "zh-CN"
    assert get_language("nope") is None


def test_rtl_flagged_for_persian_and_arabic():
    assert normalise_language("fa-IR").rtl is True
    assert normalise_language("ar-SA").rtl is True
    assert normalise_language("en-US").rtl is False


def test_tts_voice_default_present_for_every_language():
    for lang in list_languages():
        assert lang.tts_voice_default, f"missing tts voice for {lang.code}"


def test_primary_languages_full_fluency_marker():
    primary = [lang for lang in list_languages() if lang.tier is LanguageTier.PRIMARY]
    assert {lang.code for lang in primary} == {"en-US", "fa-IR", "nl-NL"}
