"""Contract tests — brand-leak lint for user-facing text (ADR-0020 Layer 1)."""

import pytest

from app.core.brand_lint import (
    FORBIDDEN_SUBSTRATE_TOKENS,
    GENERIC_USER_FACING_ERROR,
    assert_no_brand_leak,
    find_brand_leaks,
    scrub_for_user_surface,
)


def test_ct_detects_provider_names_case_insensitive():
    assert "claude" in find_brand_leaks("Powered by CLAUDE")
    assert "gpt" in find_brand_leaks("runs on GPT-4o")
    assert "qwen" in find_brand_leaks("uses Qwen under the hood")


def test_ct_clean_text_has_no_leaks():
    assert find_brand_leaks("I am Eco v.01, the on-device engine.") == []


def test_ct_empty_or_none_is_clean():
    assert find_brand_leaks("") == []
    assert find_brand_leaks(None) == []


def test_ct_assert_raises_on_leak():
    with pytest.raises(ValueError):
        assert_no_brand_leak("backed by Anthropic")


def test_ct_assert_passes_clean_text():
    assert_no_brand_leak("Fast v.01 gives quick answers.")


def test_ct_token_set_covers_new_cloud_vendors():
    for token in ("moonshot", "kimi", "gemini", "mistral"):
        assert token in FORBIDDEN_SUBSTRATE_TOKENS


# ---------------------------------------------------------------------------
# scrub_for_user_surface — the substitution gate used on ERROR paths.
# ---------------------------------------------------------------------------


def test_ct_scrub_passes_clean_text_through_unchanged():
    clean = "Eco v.01 is not reachable right now."
    assert scrub_for_user_surface(clean, fallback="fallback") == clean


def test_ct_scrub_substitutes_whole_string_on_leak():
    # Partial redaction is NOT the contract — the leaky string is replaced.
    leaked = "executor failed provider=ollama variant=qwen3.5:9b kind=transport_error"
    out = scrub_for_user_surface(leaked, fallback="Eco v.01 is unavailable.")
    assert out == "Eco v.01 is unavailable."
    assert find_brand_leaks(out) == []


def test_ct_scrub_rejects_a_leaky_fallback():
    # A caller passing a leaky fallback must not reintroduce the leak.
    out = scrub_for_user_surface("provider=ollama", fallback="try qwen again")
    assert out == GENERIC_USER_FACING_ERROR
    assert find_brand_leaks(out) == []


def test_ct_generic_error_constant_is_itself_brand_clean():
    # The last-resort string is the one that can never be substituted, so it
    # must satisfy the token set directly.
    assert find_brand_leaks(GENERIC_USER_FACING_ERROR) == []


@pytest.mark.parametrize("token", FORBIDDEN_SUBSTRATE_TOKENS)
def test_ct_scrub_catches_every_forbidden_token(token):
    # Exhaustive over the token set so a newly-added vendor is covered without
    # anyone remembering to extend this test.
    out = scrub_for_user_surface(f"connection to {token} failed", fallback="Clean.")
    assert out == "Clean."
