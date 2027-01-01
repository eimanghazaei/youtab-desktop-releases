"""The sentence that tells a model which language to answer in.

Chat, the Agents runtime and the Voice engine all need to communicate a resolved
:class:`~app.i18n.resolver.LanguageDecision` to a model, and all three used to be
free to phrase it however they liked — which in practice meant Chat had a
directive and the other two had nothing at all. Wording drift here is not
cosmetic: "answer in Persian" and "you may answer in Persian" produce different
behaviour from the same engine, so a user could get a Persian reply in Chat and
an English one from the same agent over the phone.

Kept apart from :mod:`app.youtab_chat.personality.directives` because that module
owns Chat's operator-locked persona, and the Agents runtime must not import it to
reach one shared sentence.
"""

from __future__ import annotations

from app.i18n.resolver import LanguageDecision, LanguageSource

# Sources that represent something the user actually said, as opposed to
# something the platform worked out. Only these may override the language of
# the message being answered.
_STATED_SOURCES = frozenset(
    {
        LanguageSource.USER_PROFILE,
        LanguageSource.THREAD_PREFERENCE,
        LanguageSource.REQUEST_INSTRUCTION,
    }
)


def language_instruction(decision: LanguageDecision) -> str:
    """Render ``decision`` as an instruction a model can follow.

    How binding the instruction is depends on where the decision came from. A
    stated preference is the user's own choice and must hold even when one
    message happens to be in another language — otherwise a quoted English
    sentence silently repaints a Persian conversation. An inferred language is
    weaker: it should govern this reply but must yield the moment the user
    writes in something else.
    """

    language = decision.language

    if decision.source in _STATED_SOURCES:
        rule = (
            f"Respond in {language.name} ({language.native_name}). This is an "
            "explicit choice made by the user, so it holds for this turn even if "
            "the message you are answering happens to be written in another "
            "language — for example a quoted passage, a code comment, or a "
            "proper noun."
        )
    else:
        rule = (
            f"Respond in {language.name} ({language.native_name}). This was "
            "determined from the conversation rather than stated outright, so if "
            "the user clearly writes in a different language, follow them instead "
            "and answer in theirs."
        )

    return (
        f"{rule} Never announce, explain, or apologise for the language choice, "
        "and never mention that a language was selected for you — just answer."
    )


__all__ = ["language_instruction"]
