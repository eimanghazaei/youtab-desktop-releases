"""Deterministic language resolution for every Youtab surface.

One authority, one precedence order. ``app.i18n.languages`` already owns *which*
languages exist and that the platform default is English (``en-US``); this module
owns *which one applies to a given turn*, and nothing else may decide that.

Operator-locked precedence (highest wins):

1. explicit user-profile preference
2. explicit thread/conversation preference
3. explicit language instruction in the current request
4. confidently detected language of the current user message
5. established current-thread language
6. platform fallback — English

Design notes that are contracts, not preferences:

* **English is the fallback, not a cap.** A Persian message with no explicit
  preference resolves to Persian via rule 4, because mirroring the user is the
  product behaviour. English only wins when nothing else spoke.
* **Detection never becomes a durable preference.** ``resolve_language`` is
  pure; only an explicit user action may write ``users.language``. One Persian
  sentence must not repaint a profile — see ``should_persist_preference``.
* **The engine is not an input.** Nothing in this signature accepts a provider,
  model or engine, so a routing change cannot move the answer's language.
* **Confidence matters.** Weak detection (a bare "ok", an emoji, a URL) must not
  outrank an established thread language, so detection returns a confidence and
  rule 4 only fires above ``_DETECTION_MIN_CONFIDENCE``.

OWASP coverage:

* **A01 Broken access control.** Resolution is per-request data only; it never
  reads another tenant's preference, and callers pass values they already
  authorised.
* **A09 Logging failures.** ``LanguageDecision`` carries the deciding *rule*,
  never the message text, so a decision can be audited without logging content.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum

from app.i18n.languages import DEFAULT_LANGUAGE, Language, get_language

__all__ = [
    "LanguageDecision",
    "LanguageSource",
    "detect_message_language",
    "extract_explicit_request_language",
    "resolve_language",
    "should_persist_preference",
]


class LanguageSource(str, Enum):
    """Which precedence rule decided. Safe to log — carries no content."""

    USER_PROFILE = "user_profile"
    THREAD_PREFERENCE = "thread_preference"
    REQUEST_INSTRUCTION = "request_instruction"
    DETECTED_MESSAGE = "detected_message"
    THREAD_ESTABLISHED = "thread_established"
    PLATFORM_DEFAULT = "platform_default"


@dataclass(frozen=True)
class LanguageDecision:
    """The resolved language plus the rule that produced it."""

    language: Language
    source: LanguageSource

    @property
    def code(self) -> str:
        return self.language.code

    @property
    def is_rtl(self) -> bool:
        return bool(getattr(self.language, "rtl", False))


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

# Script → canonical language. Deliberately small: detection is a *hint* that
# only outranks an established thread language when it is confident.
#
# Persian and Arabic share most of the Arabic block, so "is this fa or ar?"
# cannot be answered by the block alone. Both directions need their own
# exclusive markers, and the ambiguous remainder needs a stated default:
#
#   * Persian-exclusive: گ U+06AF, چ U+0686, پ U+067E, ژ U+0698,
#     keheh ک U+06A9 and farsi-yeh ی U+06CC (distinct code points from the
#     Arabic kaf/yeh below).
#   * Arabic-exclusive: teh-marbuta ة, kaf ك U+0643, yeh ي U+064A, and the
#     hamza forms أ إ ؤ ئ, which Persian orthography does not use.
#   * Ambiguous (e.g. «سلام» — every letter is shared): resolve to Persian.
#     Persian is a PRIMARY-tier language here and Arabic is not, so Persian is
#     the correct reading of an unmarked Arabic-script message. Answering a
#     Persian greeting in Arabic is the exact substitution bug the language
#     policy forbids, and «سلام» is the operator's stated acceptance case.
_PERSIAN_ONLY = frozenset("گچپژکی")
_ARABIC_ONLY = frozenset("ةكيأإؤئ")
_ARABIC_BLOCK = (0x0600, 0x06FF)
_CJK_BLOCK = (0x4E00, 0x9FFF)
_CYRILLIC_BLOCK = (0x0400, 0x04FF)

# Content that carries no language signal at all.
_NOISE = re.compile(r"https?://\S+|[\d\W_]+", re.UNICODE)

# Below this, detection must not override an established thread language.
_DETECTION_MIN_CONFIDENCE = 0.6

# Universal short tokens ("ok", "hi", "no") carry no reliable language signal —
# a Persian speaker types "ok" too. Requiring three letters keeps those from
# outranking an established thread language (rule 5), while still letting a
# genuine four-letter greeting like «سلام» decide.
_MIN_DETECTABLE_LETTERS = 3


def _in(cp: int, block: tuple[int, int]) -> bool:
    return block[0] <= cp <= block[1]


def detect_message_language(text: str | None) -> tuple[Language | None, float]:
    """Return ``(language, confidence)`` for a user message.

    Confidence is the share of letter characters belonging to the winning
    script. ``(None, 0.0)`` means "no usable signal" — the caller must fall
    through to the next precedence rule rather than guessing.
    """

    if not text:
        return None, 0.0
    stripped = _NOISE.sub(" ", text)
    letters = [c for c in stripped if unicodedata.category(c).startswith("L")]
    if len(letters) < _MIN_DETECTABLE_LETTERS:
        return None, 0.0

    counts: dict[str, int] = {"arabic_script": 0, "zh": 0, "ru": 0, "latin": 0}
    persian_marker = False
    arabic_marker = False
    for ch in letters:
        cp = ord(ch)
        if _in(cp, _ARABIC_BLOCK):
            counts["arabic_script"] += 1
            if ch in _PERSIAN_ONLY:
                persian_marker = True
            elif ch in _ARABIC_ONLY:
                arabic_marker = True
        elif _in(cp, _CJK_BLOCK):
            counts["zh"] += 1
        elif _in(cp, _CYRILLIC_BLOCK):
            counts["ru"] += 1
        elif ch.isascii() or unicodedata.name(ch, "").startswith("LATIN"):
            counts["latin"] += 1

    # Arabic-script text is Persian unless it carries an Arabic-exclusive letter
    # and no Persian-exclusive one. A message with both (a Persian sentence
    # quoting Arabic) stays Persian: the Persian marker is the stronger signal.
    arabic_is_really_arabic = arabic_marker and not persian_marker

    winner = max(counts, key=lambda k: counts[k])
    if counts[winner] == 0:
        return None, 0.0
    confidence = counts[winner] / len(letters)

    if winner == "arabic_script":
        code: str | None = "ar-SA" if arabic_is_really_arabic else "fa-IR"
    else:
        code = {"zh": "zh-CN", "latin": "en-US"}.get(winner)
    if code is None:  # a script we recognise but do not offer (e.g. Cyrillic)
        return None, 0.0
    return get_language(code), confidence


# An explicit, unambiguous instruction in the current request. Deliberately
# narrow: this outranks detection, so a loose pattern would let the words
# "in English" inside ordinary prose hijack the turn.
_EXPLICIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^\s*(?:reply|respond|answer|write)\s+in\s+english\b", re.I), "en-US"),
    (re.compile(r"^\s*(?:reply|respond|answer|write)\s+in\s+(?:persian|farsi)\b", re.I), "fa-IR"),
    (re.compile(r"^\s*(?:به\s+)?(?:انگلیسی|اینگلیسی)\s+(?:جواب\s+بده|بنویس)"), "en-US"),
    (re.compile(r"^\s*(?:به\s+)?فارسی\s+(?:جواب\s+بده|بنویس)"), "fa-IR"),
)


def extract_explicit_request_language(text: str | None) -> Language | None:
    """Return a language only when the message *explicitly commands* one."""

    if not text:
        return None
    for pattern, code in _EXPLICIT_PATTERNS:
        if pattern.search(text):
            return get_language(code)
    return None


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def _coerce(code: str | None) -> Language | None:
    """Tolerant lookup — an unknown or stale stored code must not raise.

    A row written before a language was retired would otherwise break every
    request for that user; falling through to the next rule is the safe read.
    """

    return get_language(code) if code else None


def resolve_language(
    *,
    user_preference: str | None = None,
    thread_preference: str | None = None,
    message_text: str | None = None,
    thread_established: str | None = None,
) -> LanguageDecision:
    """Apply the six-rule precedence order. Pure; performs no I/O.

    Every caller — Chat, Agent, Agent Call, Voice, errors, Admin — must route
    through here so one decision governs the platform.
    """

    explicit_user = _coerce(user_preference)
    if explicit_user is not None:
        return LanguageDecision(explicit_user, LanguageSource.USER_PROFILE)

    explicit_thread = _coerce(thread_preference)
    if explicit_thread is not None:
        return LanguageDecision(explicit_thread, LanguageSource.THREAD_PREFERENCE)

    instructed = extract_explicit_request_language(message_text)
    if instructed is not None:
        return LanguageDecision(instructed, LanguageSource.REQUEST_INSTRUCTION)

    detected, confidence = detect_message_language(message_text)
    if detected is not None and confidence >= _DETECTION_MIN_CONFIDENCE:
        return LanguageDecision(detected, LanguageSource.DETECTED_MESSAGE)

    established = _coerce(thread_established)
    if established is not None:
        return LanguageDecision(established, LanguageSource.THREAD_ESTABLISHED)

    return LanguageDecision(DEFAULT_LANGUAGE, LanguageSource.PLATFORM_DEFAULT)


def should_persist_preference(source: LanguageSource) -> bool:
    """Only an explicit user choice may become durable.

    Detection and the platform default are per-turn facts. Persisting them
    would let a single Persian sentence permanently repaint a profile, which
    the Owner specifically forbade.
    """

    return source in {LanguageSource.USER_PROFILE, LanguageSource.THREAD_PREFERENCE}
