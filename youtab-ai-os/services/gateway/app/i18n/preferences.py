"""Pure semantics for the stored language preferences the resolver consults.

:mod:`app.i18n.resolver` ranks a profile preference above a thread preference
above anything inferred from the message. Both of those top two rules were
unreachable until this module existed: the columns were added alongside the
resolver but nothing ever wrote them, so in practice every turn fell through to
detection and a user could not state a choice at all.

Two rules live here rather than at each call site, because there are now several
call sites — profile, thread, agent run, voice call — and they must agree:

* A stored code is always canonical. ``fa``, ``FA-IR`` and ``persian`` all
  become ``fa-IR`` on the way in, so the resolver never has to guess and two
  users who picked the same language compare equal.
* ``None`` survives as a distinct value and is never coerced to the platform
  default. "Has not chosen" and "chose English" look identical in the database
  otherwise, and only the second may outrank what the user actually writes.

Deliberately free of framework and database imports so the Chat runtime can use
it without widening its module boundary.
"""

from __future__ import annotations

from app.i18n.languages import Language, normalise_language


def validate_preference(code: str | None) -> str | None:
    """Return the canonical code for ``code``, or ``None`` meaning "unset".

    Raises :class:`~app.i18n.languages.LanguageNotSupported` for anything that
    is neither empty nor a catalog entry. Callers turn that into a 422 — falling
    back to English on an unrecognised code would store a preference the user
    never asked for and then enforce it as though they had.
    """

    if code is None or not code.strip():
        return None
    return normalise_language(code).code


def describe(code: str | None) -> dict[str, object] | None:
    """Render a stored code for an API response, or ``None`` if unset.

    Clients need the display names to label a picker and ``rtl`` to lay the
    answer out. Returning them with the stored value keeps the two surfaces from
    drifting apart as the catalog grows.
    """

    if code is None:
        return None
    language: Language = normalise_language(code)
    return {
        "code": language.code,
        "name": language.name,
        "native_name": language.native_name,
        "rtl": language.rtl,
    }


__all__ = [
    "describe",
    "validate_preference",
]
