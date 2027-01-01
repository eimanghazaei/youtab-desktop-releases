"""Per-turn language resolution for the Chat runtime.

``app.i18n.resolver`` owns the precedence rules and is deliberately pure — it
takes four strings and returns a decision. This module is the Chat-side adapter
that produces those four strings from what the runtime actually has: an
authenticated user, a thread row, the incoming message, and the loaded history.

It exists so the endpoint stays a readable pipeline and so the interesting part
— what counts as the thread's established language — is testable without a
database, an executor, or an HTTP request.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.i18n.resolver import (
    LanguageDecision,
    detect_message_language,
    resolve_language,
)

from .schemas import ChatMessageOut

# How many recent user messages define "what this thread has been speaking".
#
# Small on purpose. The established language is rule 5 — a weak signal that only
# applies when nobody stated a preference and the current message was not itself
# detectable. Reading the whole thread would let one long-ago exchange outvote
# the recent shape of the conversation, and reading only the last message would
# make the rule identical to detection, which already ran as rule 4.
_ESTABLISHED_WINDOW = 6

# A thread is only "established" in a language when the recent window agrees
# clearly. A 50/50 split is not an established language; it is a bilingual
# thread, and guessing there is worse than falling through to the platform
# default.
_ESTABLISHED_MAJORITY = 0.6


def establish_thread_language(history: Sequence[ChatMessageOut]) -> str | None:
    """Return the thread's settled language code, or ``None`` if it has none.

    Only user messages count. Assistant turns are echoes of an earlier decision,
    so counting them would let one resolution reinforce itself indefinitely —
    the thread would harden into whatever it answered first and stop following
    the user.
    """

    recent: list[str] = []
    for message in reversed(list(history)):
        if getattr(message, "role", None) != "user":
            continue
        language, confidence = detect_message_language(getattr(message, "content", None))
        if language is not None and confidence >= _ESTABLISHED_MAJORITY:
            recent.append(language.code)
        if len(recent) >= _ESTABLISHED_WINDOW:
            break

    if not recent:
        return None

    top = max(set(recent), key=recent.count)
    if recent.count(top) / len(recent) < _ESTABLISHED_MAJORITY:
        return None
    return top


def resolve_turn_language(
    *,
    user_language: str | None,
    thread_language: str | None,
    message_text: str | None,
    history: Sequence[ChatMessageOut] = (),
) -> LanguageDecision:
    """Decide the language governing one Chat turn.

    Thin by design: every precedence question is answered by
    :func:`app.i18n.resolver.resolve_language`, so Chat cannot drift from the
    platform rule. The only thing computed here is the established-thread
    signal, which needs conversation history the resolver never sees.
    """

    return resolve_language(
        user_preference=user_language,
        thread_preference=thread_language,
        message_text=message_text,
        thread_established=establish_thread_language(history),
    )


__all__ = [
    "establish_thread_language",
    "resolve_turn_language",
]
