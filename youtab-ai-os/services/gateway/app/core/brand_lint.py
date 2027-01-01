"""Brand-leak lint for any admin-authored text that reaches a USER surface.

ADR-0020 Layer 1 guarantees no raw provider/substrate name ever reaches a user.
The branded registry enforces that structurally for model identity, but the
per-engine "introduction / self-description" text is free-form admin input that
lands on a user surface — so it is the one place a vendor name could leak in.
This module is the gate for that text.

The token set is a SUPERSET of the tuple the branded-registry contract test
asserts on. It is additive: that test keeps its own tuple untouched: this list
only ever adds more names to reject, never fewer.

OWASP: A03 (injection / untrusted admin input reaching a user surface) and
A01 (a brand-policy bypass by an authorised-but-careless admin).
"""

from typing import Final, List

FORBIDDEN_SUBSTRATE_TOKENS: Final[tuple] = (
    # substrate providers
    "ollama",
    "vllm",
    "openai",
    "anthropic",
    "google",
    "moonshot",
    "mistral",
    "zhipu",
    "z.ai",
    # model families / raw model names
    "qwen",
    "gemma",
    "llama",
    "deepseek",
    "claude",
    "gpt",
    "gemini",
    "kimi",
    "glm",
)
"""Case-insensitively substring-matched, so entries must not appear inside
ordinary words. Deliberately NOT included: the bare token ``zai``. It would
match the owner surname "Ghazaei", turning any future "Eiman Ghazaei" byline
into a confusing brand-leak failure. ``z.ai`` and ``zhipu`` cover the vendor,
and ``glm`` covers every raw model id in that family (glm-4.7, glm-5.2,
glm-4.6v-flash, glm-5v-turbo)."""


GENERIC_USER_FACING_ERROR: Final[str] = "Youtab could not complete that request. Please try again."
"""Last-resort user-facing error text. Deliberately names no engine or tier.

Used when a caller's own fallback string is itself leaky — see
:func:`scrub_for_user_surface`. Kept here rather than at each call site so the
one string guaranteed brand-clean is defined next to the token list it must
satisfy (the contract test asserts exactly that).
"""


def find_brand_leaks(text: str) -> List[str]:
    """Return every forbidden substrate token present in `text`.

    Case-insensitive substring match — deliberately stricter than word-boundary
    matching, because "GPT-4o" / "claude-sonnet" style strings must be caught
    even when glued to punctuation.
    """
    if not text:
        return []
    lowered = text.lower()
    return [t for t in FORBIDDEN_SUBSTRATE_TOKENS if t in lowered]


def assert_no_brand_leak(text: str) -> None:
    """Raise ValueError naming the offending tokens. Fail closed on any hit."""
    leaks = find_brand_leaks(text)
    if leaks:
        raise ValueError(
            "introduction text leaks substrate name(s): {}. Only the branded "
            "display name may appear on a user surface (ADR-0020 Layer 1).".format(
                ", ".join(sorted(set(leaks)))
            )
        )


def scrub_for_user_surface(text: str, *, fallback: str) -> str:
    """Return `text` if it is brand-clean, else `fallback`.

    The substitution variant of :func:`assert_no_brand_leak`, for ERROR paths.
    Raising is wrong there: an exception thrown while already handling a failure
    turns a recoverable "engine unreachable" into a 500, so the caller could
    never adopt the gate. Substituting fails closed instead — a leaky string is
    replaced wholesale rather than patched, because partial redaction of an
    unbounded exception message cannot be proven complete.

    `fallback` MUST itself be brand-clean; a leaky fallback would silently
    reintroduce the leak, so it is validated and degrades to a constant.
    """
    if find_brand_leaks(fallback):
        # The caller handed us a leaky fallback. Never propagate it.
        return GENERIC_USER_FACING_ERROR
    if find_brand_leaks(text):
        return fallback
    return text
