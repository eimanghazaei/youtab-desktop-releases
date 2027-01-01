"""Language support for deterministic grounding — DERIVED from the product Canon.

The supported-language set is not redefined here. It is derived from the single
architectural language catalog :mod:`app.i18n.languages`
(``SUPPORTED_LANGUAGE_CODES`` / ``PRIMARY_LANGUAGE_CODES`` / ``normalise_language``),
whose own docstring states the supported set "is part of the architectural
contract and changes via PR + ADR". :data:`CANON_REF` records that source
verbatim so the derivation is auditable and never a guessed list.

Owner corrections 5 & 8: deterministic grounding must not silently assume English,
and it must be language-AWARE per script — sound where a strategy exists, fail
closed otherwise:

* **Grounding strategy per script** (:func:`grounding_strategy`). Latin (en, nl,
  de, fr, es, it) is SVO and uses the ordered whole-word clause grounding in
  :mod:`.validation`. Arabic script (Persian SOV, Arabic VSO) uses a distinct,
  still-sound strategy: order-independent, saturation-guarded single-clause
  co-presence, with negation detected as a word-initial marker so a bound prefix
  ("نمی‌کند") is caught; a bare-lemma negative whose verb surface changed under
  bound negation fails closed. Han (Chinese) has no reliable word boundary and
  needs a real segmenter (a dependency outside this ADR's scope), so it is refused
  and reported as a documented PARTIAL capability rather than grounded on an unsound
  substring match; Kana/Hangul/Cyrillic and every unsupported script are refused
  too. Fold hygiene (:func:`fold_for_grounding`) applies to every Arabic-script
  claim.
* **Negation across languages.** A negation in ANY supported language must be
  detectable, or a POSITIVE claim extracted from a negated foreign span
  ("nutzt **nicht**", "**ne** … **pas**") would validate as a false positive.
  The Latin per-language negation particles below are merged into one lexicon
  (:func:`negation_pattern`) so the polarity check sees a negation regardless of the
  clause's declared language; Arabic-script clauses use
  :func:`arabic_negation_pattern` (whole-word + bound-prefix markers).

Unicode/RTL hygiene (:func:`fold_for_grounding`): NFKC, plus removal of
zero-width joiners/non-joiners and bidi controls and Arabic tatweel, plus the
standard Persian/Arabic orthographic folds (Yeh/Kaf/Alef variants) and
Arabic-Indic/Persian digit folding — applied identically to source and candidate
so joining, confusables and digit spelling cannot smuggle or hide a word.
"""

from __future__ import annotations

# This module carries Persian/Arabic literals whose letters are, by design,
# "confusable" with Latin/ASCII (RUF001/2/3) — inherent to the folding tables and
# negation lexicon, not a mistake.
# ruff: noqa: RUF001, RUF002, RUF003

import re
import unicodedata

from app.i18n.languages import (  # the Canon — do not redefine the set here
    PRIMARY_LANGUAGE_CODES,
    SUPPORTED_LANGUAGE_CODES,
    Language,
    normalise_language,
)

#: The exact Canon this module derives its supported set from (auditable).
CANON_REF = "app/i18n/languages.py::SUPPORTED_LANGUAGE_CODES"

__all__ = [
    "CANON_REF",
    "SUPPORTED_LANGUAGE_CODES",
    "PRIMARY_LANGUAGE_CODES",
    "GROUNDING_RULE_VERSION",
    "resolve_supported_language",
    "dominant_script",
    "is_groundable_script",
    "grounding_strategy",
    "STRATEGY_LATIN_SVO",
    "STRATEGY_ARABIC_COPRESENCE",
    "STRATEGY_REFUSE",
    "arabic_clause_split",
    "arabic_negation_pattern",
    "ARABIC_SCRIPT_STOPWORDS",
    "fold_for_grounding",
    "NEGATION_LEXICON",
]

#: Grounding-rule version. v3 (Owner language correction, 2026-09-07) moves the
#: grounding ENGINES and per-language capability into the extensible registry
#: :mod:`app.memory_claims.lang`, and replaces the over-broad bare-``ن`` Persian
#: reject with a versioned morphological verb lexicon. v2 added Arabic-script
#: co-presence alongside v1 Latin SVO. This module now provides only the shared
#: primitives (Unicode folding, script detection, Arabic clause splitting,
#: stopwords, the merged negation lexicon) the engines build on. Bump when any of
#: those primitives change so a re-extraction under a new generation is auditable.
GROUNDING_RULE_VERSION = 4

# --- Per-language negation particles (closed function-word lists) --------------
# Keyed by the Canon's BCP-47 codes so the mapping is checked against the Canon at
# import (a code here that the Canon does not define, or a Canon code missing here,
# is a hard error — the two lists can never silently drift).
_NEGATION_BY_CODE: dict[str, tuple[str, ...]] = {
    "en-US": ("not", "no", "never", "without", "cannot", "none", "neither", "nor", "n't"),
    "fa-IR": ("نه", "نمی", "نمى", "بدون", "هیچ", "نیست", "نبود", "نخواهد", "نداره", "ندارد"),
    "nl-NL": ("niet", "geen", "nooit", "zonder", "noch", "evenmin"),
    "de-DE": ("nicht", "kein", "keine", "keinen", "nie", "niemals", "ohne", "weder"),
    "it-IT": ("non", "mai", "senza", "né", "nessun", "nessuno", "nemmeno"),
    "fr-FR": ("ne", "pas", "non", "jamais", "sans", "aucun", "aucune", "ni", "nul", "rien"),
    "ar-SA": ("لا", "لم", "لن", "ليس", "ليست", "بدون", "غير", "دون", "ما"),
    "es-ES": ("no", "nunca", "sin", "jamás", "ni", "ningún", "ninguno", "ninguna", "tampoco"),
    "zh-CN": ("不", "没", "没有", "无", "未", "非", "别", "勿", "莫"),
}

# Fail-closed integrity: the negation map and the Canon must cover the same codes.
_missing = set(SUPPORTED_LANGUAGE_CODES) - set(_NEGATION_BY_CODE)
_extra = set(_NEGATION_BY_CODE) - set(SUPPORTED_LANGUAGE_CODES)
if _missing or _extra:  # pragma: no cover - a wiring error, caught at import
    raise RuntimeError(
        f"negation lexicon drifted from the language Canon: missing={_missing} extra={_extra}"
    )

#: Every supported language's negation particles, one flat set.
NEGATION_LEXICON: frozenset[str] = frozenset(p for ps in _NEGATION_BY_CODE.values() for p in ps)


def _compile_negation(words: set[str]) -> re.Pattern[str]:
    literals = sorted((w for w in words if w != "n't"), key=len, reverse=True)
    pattern = r"\b(?:" + "|".join(re.escape(w) for w in literals) + r")\b"
    if "n't" in words:
        pattern += r"|n't\b"
    return re.compile(pattern)


_MERGED_NEGATION = _compile_negation(set(NEGATION_LEXICON))


def negation_pattern(lang: Language | None = None) -> re.Pattern[str]:
    """The negation regex to apply to a clause — ALWAYS the merged lexicon.

    Security (Greptile P1, locale spoofing): the candidate's ``locale`` is
    untrusted Engine output. An earlier version selected only the *declared*
    language's negation particles, so an Engine could tag a negated German quote
    ("Der Benutzer nutzt Teams **nicht**") as ``en-US``, run it through the
    English-only pattern, and get a POSITIVE claim admitted from a negated span.
    The declared language may therefore only ADD safety (reject an unsupported
    language / non-groundable script upstream), never NARROW the polarity check.
    Negation is detected with the MERGED lexicon regardless of the declared
    locale. The cost is that a benign English homograph of a foreign negation
    particle ("sin", "non") can over-reject — the fail-closed direction, and far
    better than admitting a false-positive fact. ``lang`` is accepted and ignored
    so existing call sites need not change."""

    return _MERGED_NEGATION


# --- Unicode / RTL folding ----------------------------------------------------
# Removed entirely (they carry no lexical content and only break word matching):
# ZWNJ, ZWJ, LRM/RLM and the bidi embedding/override/isolate controls, and the
# Arabic tatweel elongation.
_STRIP = {
    0x200C,
    0x200D,
    0x200E,
    0x200F,
    0x202A,
    0x202B,
    0x202C,
    0x202D,
    0x202E,
    0x2066,
    0x2067,
    0x2068,
    0x2069,
    0x0640,
}
# Standard Persian/Arabic orthographic folds (variants of the same letter) and
# Arabic-Indic (U+0660..) / Persian (U+06F0..) digits -> ASCII.
_FOLD = {
    "ي": "ی",
    "ك": "ک",
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ﻻ": "لا",
}
for _i, _d in enumerate("0123456789"):
    _FOLD[chr(0x0660 + _i)] = _d
    _FOLD[chr(0x06F0 + _i)] = _d

_STRIP_TABLE = {cp: None for cp in _STRIP}
_FOLD_TABLE = {ord(k): v for k, v in _FOLD.items()}


def fold_for_grounding(text: str) -> str:
    """NFKC + RTL/joiner strip + Persian/Arabic + digit fold + lowercase + collapse.

    Applied identically to the source and to every candidate field, so two spans
    that differ only in joiners, bidi controls, orthographic letter variants or
    digit script fold to the same string — and a confusable in a *different*
    script still does not, because whole-word matching happens after this fold."""

    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_STRIP_TABLE).translate(_FOLD_TABLE)
    return " ".join(text.split()).lower()


# --- Script classification ----------------------------------------------------
_SCRIPTS = ("LATIN", "ARABIC", "CJK", "HAN", "HIRAGANA", "KATAKANA", "HANGUL", "CYRILLIC")


def dominant_script(text: str) -> str:
    counts: dict[str, int] = {}
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        bucket = "other"
        if "LATIN" in name:
            bucket = "latin"
        elif "ARABIC" in name:
            bucket = "arabic"
        elif "CJK" in name or "HAN" in name:
            bucket = "han"
        elif "HIRAGANA" in name or "KATAKANA" in name:
            bucket = "kana"
        elif "HANGUL" in name:
            bucket = "hangul"
        elif "CYRILLIC" in name:
            bucket = "cyrillic"
        counts[bucket] = counts.get(bucket, 0) + 1
    if not counts:
        return "none"
    return max(counts, key=lambda k: counts[k])


def is_groundable_script(text: str) -> bool:
    """Whether SOME deterministic grounding strategy is sound for ``text``'s script.

    True for Latin (SVO ordered grounding) and Arabic (Persian/Arabic
    order-independent co-presence grounding). False for Han/Kana/Hangul (no reliable
    word boundary without a segmenter) and every non-supported script.
    """

    return grounding_strategy(text) != STRATEGY_REFUSE


# --- Grounding strategy per script --------------------------------------------
#
# Different scripts need different SOUND grounding strategies (Owner blocker 8):
#
# * Latin (en/nl/de/fr/es/it) is SVO: the ordered whole-word clause grounding in
#   :mod:`.validation` holds — subject before predicate, object the predicate's
#   near-adjacent complement.
# * Arabic script (Persian fa = SOV, Arabic ar = VSO) does NOT obey SVO order, and
#   Persian carries negation as a BOUND prefix ("نمی‌کند"). It gets a distinct,
#   still-sound strategy: order-INDEPENDENT co-presence of subject/predicate/object
#   inside ONE simple clause that is SATURATED by the relation (no leftover content
#   token that could be an alternative argument), with negation detected as a
#   word-initial marker so a bound prefix is caught. Anything more complex than a
#   simple clause fails closed.
# * Han (Chinese) has no word boundary; sound grounding needs a real segmenter
#   (a dependency outside this ADR's scope). Substring matching would admit false
#   positives (an object that is a substring of an unrelated compound), so Chinese
#   is REFUSED here and reported as a documented partial capability — never grounded
#   unsoundly. Kana/Hangul/Cyrillic and every other script are likewise refused.
STRATEGY_LATIN_SVO = "latin_svo"
STRATEGY_ARABIC_COPRESENCE = "arabic_copresence"
STRATEGY_REFUSE = "refuse"


def grounding_strategy(text: str) -> str:
    """The sound grounding strategy for ``text``'s dominant script (or refuse)."""

    script = dominant_script(text)
    if script in ("latin", "none"):
        return STRATEGY_LATIN_SVO
    if script == "arabic":
        return STRATEGY_ARABIC_COPRESENCE
    return STRATEGY_REFUSE


#: Persian + Arabic clause markers (space-separated) plus punctuation, on which a
#: quote is split into clauses. Best-effort: a *bound* conjunction that is not
#: isolated here does not weaken soundness, because the saturation guard rejects any
#: clause that still carries leftover content.
_ARABIC_CLAUSE_WORDS = (
    # Persian
    "و",
    "یا",
    "اما",
    "ولی",
    "که",
    "چون",
    "زیرا",
    "اگر",
    "وقتی",
    "سپس",
    "پس",
    "بلکه",
    # Arabic (folded: ي->ی, ك->ک, أ/إ/آ->ا)
    "او",
    "لکن",
    "الذی",
    "التی",
    "لان",
    "لأن",
    "إذا",
    "اذا",
    "ثم",
    "بل",
)
_ARABIC_CLAUSE_JOIN = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in _ARABIC_CLAUSE_WORDS) + r")\b" r"|[،؛؟!?.,:;]"
)


def arabic_clause_split(text_norm: str) -> list[str]:
    """Split a folded Arabic-script quote into clauses on clause markers/punctuation."""

    return [c for c in _ARABIC_CLAUSE_JOIN.split(text_norm) if c and c.strip()]


#: Persian + Arabic function words (folded). A clause is grounded only when every
#: token outside the relation terms is one of these (or a negation marker) — so a
#: content word that could be an alternative subject/object forces a refusal.
ARABIC_SCRIPT_STOPWORDS: frozenset[str] = frozenset(
    {
        # Persian
        "را",
        "به",
        "از",
        "در",
        "با",
        "بر",
        "این",
        "آن",
        "یک",
        "برای",
        "تا",
        "هم",
        "نیز",
        "هر",
        "است",
        "هست",
        "بود",
        "شد",
        "می",
        "خیلی",
        "بسیار",
        "چه",
        "خود",
        "او",
        "من",
        "تو",
        "ما",
        "شما",
        "آنها",
        "کرد",
        "دارد",
        "شده",
        # Arabic (folded)
        "ال",
        "فی",
        "الی",
        "علی",
        "عن",
        "مع",
        "هذا",
        "هذه",
        "ذلک",
        "ان",
        "قد",
        "کان",
        "هو",
        "هی",
        "ها",
        "علیه",
        "لدی",
        "عند",
        "کل",
        "الذی",
        "التی",
    }
)

#: Standalone Persian/Arabic negation words (whole-word) and bound-prefix negation
#: markers (word-initial), kept separate so a bound prefix such as "نمی" in
#: "نمیکند" (after ZWNJ fold) is detected while a whole-word marker is not matched
#: mid-token. Over-detection (a benign word starting with a prefix marker) is the
#: fail-closed direction — a positive claim is refused, never a false positive.
_ARABIC_WHOLEWORD_NEG = (
    "نه",
    "نیست",
    "نیستند",
    "نبود",
    "ندارد",
    "نداره",
    "نخواهد",
    "بدون",
    "هیچ",
    "لا",
    "لم",
    "لن",
    "لیس",
    "لیست",
    "غیر",
    "دون",
    "ما",
)
_ARABIC_PREFIX_NEG = ("نمی", "نمى")
_ARABIC_NEGATION = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in _ARABIC_WHOLEWORD_NEG) + r")\b"
    r"|(?:(?<=\s)|^)(?:" + "|".join(re.escape(w) for w in _ARABIC_PREFIX_NEG) + r")"
)


def arabic_negation_pattern() -> re.Pattern[str]:
    """Negation regex for Arabic-script clauses (whole-word + bound-prefix markers)."""

    return _ARABIC_NEGATION


# NOTE (Owner §3): the earlier over-broad bare-``ن`` reject lived here. It rejected
# EVERY word beginning with ن — including valid Persian nouns (نور "light",
# نام "name", نتیجه "result") — which reduced capability to almost nothing. Persian
# bound negation is now resolved morphologically against a versioned verb lexicon in
# :mod:`app.memory_claims.lang.persian_lexicon` / :mod:`app.memory_claims.lang.grounding`
# (نمی/ن + a KNOWN stem is a negation; a ن-initial non-verb is accepted normally),
# and the co-presence saturation guard fails closed on any unexplained content token,
# so an unknown negated verb still cannot smuggle a positive claim through. The bare-ن
# heuristic is deliberately gone.


def resolve_supported_language(locale: str | None) -> Language | None:
    """Resolve a candidate locale against the Canon, or raise LanguageNotSupported.

    ``None``/empty returns ``None`` (unknown — grounding falls back to script
    detection). A recognised alias returns its canonical :class:`Language`. An
    unrecognised, non-empty code raises, so a claim tagged with a language the
    product does not support fails closed instead of being grounded as if English.
    """

    if not locale or not locale.strip():
        return None
    return normalise_language(locale)  # raises LanguageNotSupported on an unknown code
