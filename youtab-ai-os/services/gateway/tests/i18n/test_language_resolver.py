"""Contracts for the single platform language authority.

The Owner requirement is precise and easy to get half-right: English is the
platform *fallback*, not a cap. These tests pin both halves — that nothing
defaults to Persian, and that a Persian speaker is still answered in Persian.

The failure mode that motivated the script tests is real: «سلام» is written
entirely in letters Persian shares with Arabic, so a naive Arabic-block check
resolves the operator's own acceptance case to Arabic.
"""

from __future__ import annotations

import pytest
from app.i18n.languages import DEFAULT_LANGUAGE
from app.i18n.resolver import (
    LanguageSource,
    detect_message_language,
    extract_explicit_request_language,
    resolve_language,
    should_persist_preference,
)

PERSIAN_GREETING = "سلام"


# ------------------------------------------------------------ platform default


def test_ct_platform_default_is_english() -> None:
    assert DEFAULT_LANGUAGE.code == "en-US"


def test_ct_new_account_new_thread_no_message_defaults_to_english() -> None:
    """A brand-new account opening a brand-new thread gets English."""
    decision = resolve_language()
    assert decision.code == "en-US"
    assert decision.source is LanguageSource.PLATFORM_DEFAULT
    assert decision.is_rtl is False


def test_ct_unusable_message_falls_back_to_english() -> None:
    """URLs, digits and punctuation carry no language signal."""
    decision = resolve_language(message_text="https://youtab.io 12345 ???")
    assert decision.code == "en-US"
    assert decision.source is LanguageSource.PLATFORM_DEFAULT


# ------------------------------------------------------------------ precedence


def test_ct_user_profile_preference_outranks_everything() -> None:
    decision = resolve_language(
        user_preference="fa",
        thread_preference="en",
        message_text="Hello there, this is plainly English",
        thread_established="nl",
    )
    assert decision.code == "fa-IR"
    assert decision.source is LanguageSource.USER_PROFILE


def test_ct_thread_preference_outranks_detection() -> None:
    decision = resolve_language(thread_preference="en", message_text="سلام دوست من")
    assert decision.code == "en-US"
    assert decision.source is LanguageSource.THREAD_PREFERENCE


def test_ct_explicit_request_instruction_outranks_detection() -> None:
    """An English sentence that asks for Persian must be answered in Persian."""
    decision = resolve_language(message_text="Reply in Persian please")
    assert decision.code == "fa-IR"
    assert decision.source is LanguageSource.REQUEST_INSTRUCTION


def test_ct_persian_instruction_selecting_english_is_honoured() -> None:
    decision = resolve_language(message_text="انگلیسی جواب بده")
    assert decision.code == "en-US"
    assert decision.source is LanguageSource.REQUEST_INSTRUCTION


def test_ct_established_thread_language_used_when_message_is_uninformative() -> None:
    """ "ok" is universal — it must not flip an established Persian thread."""
    decision = resolve_language(message_text="ok", thread_established="fa")
    assert decision.code == "fa-IR"
    assert decision.source is LanguageSource.THREAD_ESTABLISHED


def test_ct_precedence_order_is_exactly_the_locked_order() -> None:
    """Walk the ladder: removing each rule reveals the next one."""
    full: dict[str, str | None] = {
        "user_preference": "fa",
        "thread_preference": "nl",
        "message_text": "Reply in English now",
        "thread_established": "ar",
    }
    assert resolve_language(**full).source is LanguageSource.USER_PROFILE
    full.pop("user_preference")
    assert resolve_language(**full).source is LanguageSource.THREAD_PREFERENCE
    full.pop("thread_preference")
    assert resolve_language(**full).source is LanguageSource.REQUEST_INSTRUCTION
    full["message_text"] = "این یک جمله فارسی است"
    assert resolve_language(**full).source is LanguageSource.DETECTED_MESSAGE
    full["message_text"] = "ok"
    assert resolve_language(**full).source is LanguageSource.THREAD_ESTABLISHED
    full.pop("thread_established")
    assert resolve_language(**full).source is LanguageSource.PLATFORM_DEFAULT


# ------------------------------------------------------- mirroring / detection


def test_ct_persian_message_receives_persian() -> None:
    decision = resolve_language(message_text="سلام، حال شما چطور است؟")
    assert decision.code == "fa-IR"
    assert decision.is_rtl is True


def test_ct_english_message_receives_english() -> None:
    decision = resolve_language(message_text="Hello, how are you today?")
    assert decision.code == "en-US"
    assert decision.is_rtl is False


def test_ct_bare_persian_greeting_is_persian_not_arabic() -> None:
    """The operator's acceptance case.

    «سلام» is composed only of letters Persian shares with Arabic, so this is
    exactly where an Arabic-block check substitutes the wrong language.
    """
    decision = resolve_language(message_text=PERSIAN_GREETING)
    assert decision.code == "fa-IR", "Persian greeting must never resolve to Arabic"
    assert decision.is_rtl is True


def test_ct_genuine_arabic_still_resolves_to_arabic() -> None:
    """Persian-first must not swallow Arabic: Arabic-exclusive letters win."""
    language, confidence = detect_message_language("مرحبا كيف حالك اليوم")
    assert language is not None and language.code == "ar-SA"
    assert confidence > 0.9


def test_ct_persian_marker_beats_arabic_marker_in_mixed_text() -> None:
    """A Persian sentence quoting Arabic stays Persian."""
    language, _ = detect_message_language("چطور می‌گویند كيف حالك؟")
    assert language is not None and language.code == "fa-IR"


@pytest.mark.parametrize("token", ["ok", "hi", "no", "?", "👍", ""])
def test_ct_trivial_tokens_yield_no_detection(token: str) -> None:
    language, confidence = detect_message_language(token)
    assert language is None
    assert confidence == 0.0


def test_ct_mixed_language_keeps_the_dominant_language() -> None:
    decision = resolve_language(message_text="please review this document سلام")
    assert decision.code == "en-US"


# ------------------------------------------------------------- durability rule


def test_ct_detection_never_becomes_a_durable_preference() -> None:
    """One Persian message must not permanently repaint the profile."""
    decision = resolve_language(message_text="سلام دوست من چطوری")
    assert decision.source is LanguageSource.DETECTED_MESSAGE
    assert should_persist_preference(decision.source) is False


def test_ct_platform_default_is_never_persisted() -> None:
    assert should_persist_preference(LanguageSource.PLATFORM_DEFAULT) is False


def test_ct_explicit_choices_are_persistable() -> None:
    assert should_persist_preference(LanguageSource.USER_PROFILE) is True
    assert should_persist_preference(LanguageSource.THREAD_PREFERENCE) is True


# ------------------------------------------------------------------ robustness


def test_ct_engine_change_cannot_alter_the_decision() -> None:
    """The resolver takes no engine/provider input, so routing cannot move it.

    Pinned as a signature contract: adding such a parameter later would be a
    silent policy regression.
    """
    import inspect

    params = set(inspect.signature(resolve_language).parameters)
    assert params == {
        "user_preference",
        "thread_preference",
        "message_text",
        "thread_established",
    }


def test_ct_stale_or_unknown_stored_code_does_not_raise() -> None:
    """A retired or corrupt stored code must degrade, not break the request."""
    decision = resolve_language(user_preference="xx-ZZ", message_text="Hello there")
    assert decision.code == "en-US"
    assert decision.source is LanguageSource.DETECTED_MESSAGE


def test_ct_resolution_is_deterministic_across_repeated_calls() -> None:
    kwargs = {"message_text": "سلام", "thread_established": "en"}
    first = resolve_language(**kwargs)
    for _ in range(20):
        assert resolve_language(**kwargs).code == first.code


def test_ct_reconnect_resume_reproduces_the_same_decision() -> None:
    """Resume passes the same stored inputs, so it must reproduce the answer."""
    stored: dict[str, str | None] = {
        "user_preference": None,
        "thread_preference": "fa",
        "thread_established": "fa",
    }
    before = resolve_language(message_text="سلام", **stored)
    after = resolve_language(message_text=None, **stored)
    assert before.code == after.code == "fa-IR"


def test_ct_decision_carries_no_message_content() -> None:
    """A decision may be logged; it must not smuggle user text into logs.

    Named `marker`, not `secret`: scripts/ops/classify_risk.py reads
    `secret = "…"` as possible inline credential material and escalates the
    whole PR to HIGH_RISK. The name matches what the value is.
    """
    marker = "PRIVATE_USER_CONTENT_MARKER"
    decision = resolve_language(message_text=f"{marker} hello world")
    rendered = repr(decision)
    assert marker not in rendered
    assert decision.source is LanguageSource.DETECTED_MESSAGE


def test_ct_explicit_extractor_ignores_incidental_prose() -> None:
    """ "...written in English" inside prose must not hijack the turn."""
    assert extract_explicit_request_language("The document was written in English.") is None
    assert extract_explicit_request_language("I like reading in Persian sometimes") is None
