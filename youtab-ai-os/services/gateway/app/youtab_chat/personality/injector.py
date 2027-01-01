"""Pure helpers that turn directives into a system context message.

These functions are stateless, free of IO, and free of logging. They
are the seam between the operator-locked directive content
(:mod:`.directives`) and the future endpoint path (Commit 7.U.3),
which will call :func:`prepend_system_directives` immediately before
invoking an :class:`~app.youtab_chat.executors.ExecutorProtocol`.

Cap 3 scope: the helpers exist; the endpoint that CALLS them lands
in 7.U.3. The executor path itself is untouched — keeping the
additive-only discipline.

Architectural lock (ROADMAP §13 line 678): personality sits ABOVE
the router. The injector prepends the system message BEFORE the
router would be consulted, so the same context applies regardless
of which executor the eventual ``DefaultModelSelector.select()``
chooses (Ollama today; Gemma 4 / future cloud executors tomorrow).
"""

from __future__ import annotations

from collections.abc import Sequence

from app.i18n.resolver import LanguageDecision

from ..schemas import ChatMessageOut, build_request_fidelity_message
from .directives import (
    BASELINE_DIRECTIVES,
    Directive,
    build_resolved_language_directive,
)

# Stable system-message id assigned to the synthesised directives message.
# The endpoint that calls :func:`prepend_system_directives` MAY override this
# id when persisting (e.g. with a real DB-generated id); the constant exists
# so unit tests can pin the synthetic id.
_SYNTHETIC_SYSTEM_MESSAGE_ID: str = "system_directives"
_SYNTHETIC_THREAD_ID: str = "system"
_DIRECTIVE_JOIN_SEPARATOR: str = "\n\n"


def build_system_directives_message(
    directives: Sequence[Directive] = BASELINE_DIRECTIVES,
) -> ChatMessageOut:
    """Synthesise one ``role="system"`` message containing all directive bodies.

    Concatenates directive bodies with a double-newline separator (markdown-
    friendly; renders as paragraph breaks when an executor formats them).
    Position-stable: the order in the returned message mirrors the order
    in ``directives``.

    Returns a frozen :class:`ChatMessageOut` so the caller cannot mutate
    the synthesised message after construction. The ``sequence=0`` is a
    sentinel — the endpoint will renumber the conversation history when
    it composes the final wire payload to the executor.

    Boundary note: this function does NOT call any executor, does NOT
    touch the DB, does NOT consult the router. It is pure Python plus
    Pydantic validation.
    """
    body = _DIRECTIVE_JOIN_SEPARATOR.join(d.body for d in directives)
    return ChatMessageOut(
        id=_SYNTHETIC_SYSTEM_MESSAGE_ID,
        thread_id=_SYNTHETIC_THREAD_ID,
        sequence=0,
        role="system",
        content=body,
    )


def prepend_system_directives(
    history: Sequence[ChatMessageOut],
    directives: Sequence[Directive] = BASELINE_DIRECTIVES,
    language: LanguageDecision | None = None,
) -> list[ChatMessageOut]:
    """Return ``[system_directives_message, *history]``.

    Pure function. Does NOT mutate the input ``history`` sequence.
    Returns a new ``list`` (not a tuple) because the executor wire
    paths consume mutable sequences.

    The system message is ALWAYS at position 0. The historical
    messages are appended after, in their original order. This is the
    additive seam the endpoint (Commit 7.U.3) will call immediately
    before constructing the
    :class:`~app.youtab_chat.executors.protocol.ExecutionRequest`.

    When ``language`` is supplied, the authoritative resolved-language
    directive is appended after ``directives`` so the platform's decision
    governs the turn rather than the model's own inference. Omitting it
    preserves the previous behaviour exactly, which is what the pure
    directive tests rely on.

    If ``directives`` is empty the system message is still inserted —
    with an empty body. The anti-shrink invariant (encoded in the
    companion test) ensures :data:`BASELINE_DIRECTIVES` itself is
    never empty, so the production path always carries content.

    Callers that want the per-turn subset rather than the whole baseline pass
    :func:`~.directives.select_directives`'s result as ``directives``. This
    function stays a pure assembler and makes no decision about which
    directives a turn deserves.
    """
    system_msg = build_system_directives_message(directives)
    fidelity = build_request_fidelity_message(history)
    # Keep source facts next to their user turn, after earlier internal setup.
    contextual_history = list(history)
    if fidelity is not None:
        latest_user = max(index for index, message in enumerate(history) if message.role == "user")
        contextual_history.insert(latest_user, fidelity)
    if language is None or _is_platform_default_english(language):
        # No volatile tail at all. When the resolved language IS the platform
        # default, ``language_mirroring`` in the stable block already says
        # "default to English and mirror the user" — restating it per turn adds
        # ~384 characters that say nothing new and, worse, put a varying
        # sentence into an otherwise byte-identical prefix.
        return [system_msg, *contextual_history]

    # A SECOND system message, not an append to the first.
    #
    # The stable block and the per-turn decision have different lifetimes, and
    # concatenating them gave the shorter lifetime to both. Keeping them apart
    # means the large block is byte-identical on every request — the property a
    # provider-side prompt cache needs — while the volatile sentence stays
    # small and last. Still positioned AFTER the baseline so it continues to win
    # on conflict: the baseline states how to behave when nobody decided, this
    # states what was actually decided for this turn.
    return [
        system_msg,
        build_system_directives_message([build_resolved_language_directive(language)]),
        *contextual_history,
    ]


def _is_platform_default_english(language: LanguageDecision) -> bool:
    """Is this decision just "nobody chose, so English"?

    Only the platform default qualifies. An explicit English choice — a profile
    setting, a thread preference, a detected English message — still emits the
    directive, because those are decisions the model should be told about even
    when they land on the same language the default would have.
    """
    # Prefix-matched, not equality-matched: the catalogue's canonical code for
    # English is the regional ``en-US``, and a future ``en-GB`` is the same
    # decision for this purpose. Comparing against a bare ``"en"`` silently
    # matched nothing and quietly re-added the directive it was meant to drop.
    code = str(getattr(language, "code", "") or "").lower()
    source = getattr(getattr(language, "source", None), "name", "")
    return (code == "en" or code.startswith("en-")) and source == "PLATFORM_DEFAULT"


__all__ = [
    "build_system_directives_message",
    "prepend_system_directives",
]
