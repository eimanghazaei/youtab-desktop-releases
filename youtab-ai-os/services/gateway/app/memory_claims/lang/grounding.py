"""Grounding engines — the sound, provider-neutral relation-grounding strategies.

Two engines cover every currently-supported script; a third refuses. Adding a
Latin language reuses :data:`LATIN_ENGINE` with no new code; adding a new-script
language adds an engine here and a profile in :mod:`.registry` — the validation
state machine is untouched. This is the "relation-grounding strategy" capability
the Owner's correction (§8) names.

* :class:`LatinSVOEngine` — Latin scripts are SVO: subject before predicate,
  object the predicate's near-adjacent complement, within ONE clause. Polarity is
  read with a **cross-lingual** negation floor (every supported language's
  particles) so a negated span mis-tagged with a foreign locale cannot be admitted
  as positive, plus per-family ambiguity (focus adverb + negation, minimiser).
* :class:`ArabicCopresenceEngine` — Persian (SOV) and Arabic (VSO) do not obey SVO
  order. The relation grounds when one clause carries subject + predicate + object
  in ANY order and is **saturated** (no leftover content token that could be an
  alternative argument). Persian bound negation is resolved with the versioned verb
  lexicon (:mod:`.persian_lexicon`) — a real morphological rule, NOT a bare
  ``ن``-prefix reject (Owner §3). Arabic standalone negation (لا/ما/لم/لن/ليس) is
  detected as clause negators. Verbs outside the lexicon are not force-rejected:
  the saturation guard refuses any clause carrying an unexplained content token, so
  a missed unknown negation fails closed instead of smuggling a positive claim.
* :class:`RefuseEngine` — no sound deterministic strategy (Han without a
  segmenter, Kana/Hangul/Cyrillic): refuse and report honestly.
"""

from __future__ import annotations

# This module carries Persian/Arabic string literals whose letters are, by design,
# "confusable" with Latin/ASCII (RUF001/2/3). That is inherent to storing the
# lexicon and negation particles, not a mistake — silence those rules file-wide.
# ruff: noqa: RUF001, RUF002, RUF003
import re

from ..extraction.language import (
    ARABIC_SCRIPT_STOPWORDS,
    arabic_clause_split,
)
from .base import GroundingOutcome
from .persian_lexicon import (
    PAST_STEMS,
    PERSIAN_LEXICON_VERSION,
    PERSIAN_STANDALONE_NEGATIVES,
    PRESENT_STEMS,
)

# --- Cross-lingual negation floor (Latin) -------------------------------------
# Every supported Latin language's negation particles, merged. The declared locale
# is untrusted, so negation is detected regardless of it — the declared locale may
# only ADD safety, never narrow this. Merged from the per-language closed lists.
_LATIN_NEGATION_WORDS: frozenset[str] = frozenset(
    {
        # en
        "not",
        "no",
        "never",
        "without",
        "cannot",
        "none",
        "neither",
        "nor",
        # nl
        "niet",
        "geen",
        "nooit",
        "zonder",
        "noch",
        "evenmin",
        "nergens",
        "niets",
        "niemand",
        # de
        "nicht",
        "kein",
        "keine",
        "keinen",
        "keiner",
        "keinem",
        "nie",
        "niemals",
        "ohne",
        "weder",
        "nichts",
        "nirgends",
        # fr
        "ne",
        "pas",
        "non",
        "jamais",
        "sans",
        "aucun",
        "aucune",
        "ni",
        "nul",
        "rien",
        "personne",
        "point",
        # es
        "nunca",
        "sin",
        "jamás",
        "jamas",
        "ningún",
        "ningun",
        "ninguno",
        "ninguna",
        "tampoco",
        "nada",
        "nadie",
        # it
        "mai",
        "senza",
        "né",
        "ne'",
        "nessun",
        "nessuno",
        "nessuna",
        "nemmeno",
        "niente",
        "nulla",
    }
)


def _compile_words(words: frozenset[str]) -> re.Pattern[str]:
    literals = sorted(words, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in literals) + r")\b")


_LATIN_NEGATION = _compile_words(_LATIN_NEGATION_WORDS)
# English contraction n't (handled separately — no word boundary before it).
_LATIN_NT = re.compile(r"n't\b")

#: CONTIGUOUS affirmative idioms ("not only X") that assert the positive despite a
#: negation word. Stripped before the negation scan. Contiguity (the two words
#: adjacent) is what keeps this safe: "does not use only X" is not matched, only the
#: fixed "not only"-family idiom is. Cross-family, all unambiguously affirmative.
_LATIN_AFFIRMATIVE = re.compile(
    r"\b(?:"
    r"not only|not just|not merely|not to mention|no doubt|none other|no less|"
    r"no fewer|not unlike|none the less|nonetheless|not the least|"  # en
    r"niet alleen|niet enkel|niet slechts|"  # nl
    r"nicht nur|nicht bloß|nicht bloss|nicht allein|"  # de
    r"non seulement|pas seulement|"  # fr
    r"no solo|no sólo|no solamente|"  # es
    r"non solo|non soltanto|non solamente"  # it
    r")\b"
)
#: Focus adverbs (all Latin families). A negation + focus adverb in one clause is
#: ambiguous between emphasis and real negation → fail closed.
_LATIN_FOCUS = _compile_words(
    frozenset(
        {
            "only",
            "just",
            "merely",
            "simply",  # en
            "alleen",
            "slechts",
            "enkel",
            "louter",  # nl
            "nur",
            "bloß",
            "bloss",
            "lediglich",  # de
            "seulement",
            "uniquement",  # fr
            "solo",
            "sólo",
            "solamente",
            "únicamente",
            "unicamente",  # es
            "soltanto",  # it
        }
    )
)
#: Minimising / degree adverbs that make polarity genuinely ambiguous ("hardly
#: uses") — the positive overstates and the negative understates the evidence, so
#: refuse both polarities. Merged across Latin families.
_LATIN_MINIMIZER = _compile_words(
    frozenset(
        {
            "hardly",
            "barely",
            "scarcely",
            "scarce",
            "rarely",
            "seldom",  # en
            "nauwelijks",
            "amper",
            "zelden",
            "ternauwernood",  # nl
            "kaum",
            "selten",  # de
            "rarement",
            "guère",
            "guere",  # fr
            "apenas",
            "raramente",  # es
            "appena",
            "raro",
            "rado",  # it
        }
    )
)

#: A hard cap on the predicate→object gap, on top of the function-word allowlist.
_MAX_RELATION_GAP_WORDS = 4
#: The ONLY tokens allowed between a predicate and its direct object: a closed set
#: of function words. Anything else (a preposition, conjunction or content word)
#: means the candidate object is not the predicate's direct complement. Negation
#: determiners are function words and DO legitimately sit here ("gebruikt geen
#: Slack", "n'utilise pas Slack"), so the merged negation lexicon is unioned in —
#: polarity is decided separately, so allowing them in the gap never hides a
#: negation, it only lets the object bind through it.
_GAP_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "his",
        "her",
        "their",
        "its",
        "our",
        "my",
        "your",
        "some",
        "any",
        "all",
        "both",
        "each",
        "every",
        "several",
        "many",
        "much",
        "more",
        "most",
        "few",
        "fewer",
        "less",
        "only",
        "just",
        "also",
        "even",
        "still",
        "really",
        "very",
        "quite",
        "rather",
        "merely",
        "simply",
        "so",
        # articles / determiners in the other Latin families
        "de",
        "het",
        "een",  # nl
        "der",
        "die",
        "das",
        "den",
        "dem",
        "ein",
        "eine",
        "einen",
        "einem",  # de
        "le",
        "la",
        "les",
        "un",
        "une",
        "des",
        "du",  # fr
        "el",
        "los",
        "las",
        "una",
        "unos",
        "unas",  # es
        "il",
        "lo",
        "gli",
        "uno",  # it
    }
)
_GAP_STOPWORDS: frozenset[str] = _GAP_FUNCTION_WORDS | _LATIN_NEGATION_WORDS
#: Clause/sentence boundary for Latin scripts (coordinating/subordinating/causal
#: conjunctions, relatives, clause punctuation and sentence terminators).
_LATIN_CLAUSE_JOIN = re.compile(
    r"\b(?:and|or|but|nor|then|also|while|whereas|because|since|as|if|when|"
    r"whenever|although|though|unless|until|before|after|so|that|which|who|"
    r"whom|whose|where|whether|once|for)\b|[,;:.!?]"
)


def _word_present(clause: str, term: str) -> bool:
    """Whole-word/phrase presence (so "lack" is not found inside "Slack")."""

    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", clause) is not None


class LatinSVOEngine:
    """Ordered SVO grounding for Latin scripts (en/nl/de/fr/es/it)."""

    version = "latin-svo-2.0.0"

    def _clauses(self, quote_norm: str) -> list[str]:
        return [c for c in _LATIN_CLAUSE_JOIN.split(quote_norm) if c and c.strip()]

    def _polarity(self, clause: str) -> GroundingOutcome:
        scan = _LATIN_AFFIRMATIVE.sub(" ", clause)
        negated = _LATIN_NEGATION.search(scan) is not None or _LATIN_NT.search(scan) is not None
        if negated and _LATIN_FOCUS.search(scan):
            return GroundingOutcome.unresolved(clause, "ambiguous_focus_negation")
        if _LATIN_MINIMIZER.search(scan):
            return GroundingOutcome.unresolved(clause, "ambiguous_minimizer_polarity")
        return GroundingOutcome(clause=clause, negated=negated)

    def ground(
        self,
        quote_norm: str,
        subject_norm: str,
        predicate_norm: str,
        object_norm: str | None,
    ) -> GroundingOutcome:
        saw_predicate = False
        for clause in self._clauses(quote_norm):
            pmatch = re.search(rf"(?<!\w){re.escape(predicate_norm)}(?!\w)", clause)
            if pmatch is None:
                continue
            saw_predicate = True
            subject_before = any(
                m.end() <= pmatch.start()
                for m in re.finditer(rf"(?<!\w){re.escape(subject_norm)}(?!\w)", clause)
            )
            if not subject_before:
                continue
            if object_norm is None:  # BOOLEAN: truth carried by predicate + polarity
                return self._polarity(clause)
            for om in re.finditer(rf"(?<!\w){re.escape(object_norm)}(?!\w)", clause):
                if om.start() < pmatch.end():
                    continue
                gap_tokens = clause[pmatch.end() : om.start()].split()
                if len(gap_tokens) <= _MAX_RELATION_GAP_WORDS and all(
                    tok in _GAP_STOPWORDS for tok in gap_tokens
                ):
                    return self._polarity(clause)
        if not saw_predicate:
            return GroundingOutcome.fail("predicate_not_in_quote")
        return GroundingOutcome.fail("relation_not_grounded_in_one_clause")


# --- Persian / Arabic morphology ----------------------------------------------
#: Irregular Persian copula/existential negatives (positive surface -> negated).
_PERSIAN_IRREGULAR_NEG: dict[str, str] = {
    "است": "نیست",
    "هست": "نیست",
    "هستند": "نیستند",
    "دارد": "ندارد",
    "دارند": "ندارند",
    "دارم": "ندارم",
    "داری": "نداری",
    "داریم": "نداریم",
    "دارید": "ندارید",
    "بود": "نبود",
    "بودند": "نبودند",
}
#: Persian/Arabic minimising & hedging tokens (folded) → polarity ambiguous.
_ARABIC_MINIMIZER_HEDGE: frozenset[str] = frozenset(
    {
        # Persian minimisers / hedges
        "ندرت",
        "بندرت",
        "کمتر",
        "گاهی",
        "بعضی",
        "شاید",
        "احتمالا",
        "احتمالاً",
        "تقریبا",
        "تقریباً",
        "کمابیش",
        "گهگاه",
        # Arabic minimisers / hedges
        "نادرا",
        "نادراً",
        "احیانا",
        "ربما",
        "قلیلا",
    }
)
#: Arabic standalone negation particles (folded: ي→ی, ك→ک).
_ARABIC_STANDALONE_NEG: frozenset[str] = frozenset(
    {"لا", "لم", "لن", "لیس", "لیست", "ما", "غیر", "دون", "بدون", "لیسا", "لیسوا"}
)


def _persian_negate_token(token: str) -> str | None:
    """Deterministically derive the negated surface of a Persian verb token.

    Returns the negated surface, or ``None`` when the token is not recognisably a
    verb (so we never negate a noun). Irregular copula/existential forms are mapped;
    otherwise negation is the ``ن`` prefix (which turns می→نمی automatically).
    """

    if token in _PERSIAN_IRREGULAR_NEG:
        return _PERSIAN_IRREGULAR_NEG[token]
    if _looks_verbal(token):
        return "ن" + token
    return None


def _looks_verbal(token: str) -> bool:
    """Whether ``token`` is recognisably a (positive) Persian finite verb.

    True for a می-prefixed present form whose stem is known, a bare present/past
    stem (optionally with a personal ending), or a known copula/existential. This
    is what lets us derive a sound negated surface without a full analyser, and it
    is bounded by the versioned lexicon.
    """

    if token in _PERSIAN_IRREGULAR_NEG or token in ("است", "هست", "هستند"):
        return True
    body = token[2:] if token.startswith("می") else token
    for stem in PRESENT_STEMS | PAST_STEMS:
        # the remainder after the stem must be a plausible personal ending (short)
        if (body == stem or body.startswith(stem)) and len(body[len(stem) :]) <= 3:
            return True
    return False


def _is_negated_verb(token: str) -> bool:
    """Whether ``token`` is a negated Persian/Arabic verb surface (folded).

    Persian: ``نمی``+present-stem, or ``ن``+present/past-stem, or an irregular
    negative (نیست/ندارد/…). NOT a bare ``ن``-initial noun — the remainder after the
    negation prefix must begin with a known stem. This is the morphological rule
    that replaces the over-broad bare-``ن`` reject (Owner §3).
    """

    if token in PERSIAN_STANDALONE_NEGATIVES or token in _PERSIAN_IRREGULAR_NEG.values():
        return True
    for prefix in ("نمی", "ن"):
        if not token.startswith(prefix):
            continue
        body = token[len(prefix) :]
        for stem in PRESENT_STEMS | PAST_STEMS:
            if (body == stem or body.startswith(stem)) and len(body[len(stem) :]) <= 3:
                return True
    return False


def _clause_negators(tokens: list[str]) -> bool:
    """A standalone clause negator present (Persian نه/هیچ/بدون or Arabic لا/ما/…)."""

    for tok in tokens:
        if tok in PERSIAN_STANDALONE_NEGATIVES or tok in _ARABIC_STANDALONE_NEG:
            return True
        if _is_negated_verb(tok):
            return True
    return False


class ArabicCopresenceEngine:
    """Order-independent, saturation-guarded grounding for Persian & Arabic."""

    version = f"arabic-copresence-2.0.0+{PERSIAN_LEXICON_VERSION}"

    def _predicate_surfaces(self, predicate_norm: str) -> tuple[str, str | None]:
        """(positive surface, negated surface|None) for a predicate.

        The negated surface negates the LAST verbal token (Persian is verb-final;
        compound verbs carry negation on the light verb). Returns ``None`` for the
        negated surface when the predicate's last token is not recognisably verbal.
        """

        tokens = predicate_norm.split()
        if not tokens:
            return predicate_norm, None
        neg_last = _persian_negate_token(tokens[-1])
        if neg_last is None:
            return predicate_norm, None
        negated = " ".join(tokens[:-1] + [neg_last]).strip()
        return predicate_norm, negated

    def ground(
        self,
        quote_norm: str,
        subject_norm: str,
        predicate_norm: str,
        object_norm: str | None,
    ) -> GroundingOutcome:
        positive_surface, negated_surface = self._predicate_surfaces(predicate_norm)
        saw_predicate = False
        for clause in arabic_clause_split(quote_norm):
            tokens = clause.split()
            # Minimiser / hedge anywhere in the clause → polarity ambiguous, but only
            # once the relation actually lives in this clause (subject + some
            # predicate surface), so an unrelated clause's hedge does not refuse.
            relation_here = _word_present(clause, subject_norm) and (
                _word_present(clause, positive_surface)
                or bool(negated_surface and _word_present(clause, negated_surface))
            )
            if relation_here and any(t in _ARABIC_MINIMIZER_HEDGE for t in tokens):
                return GroundingOutcome.unresolved(clause, "ambiguous_minimizer_polarity")
            matched_surface: str | None = None
            surface_negated = False
            if _word_present(clause, positive_surface):
                matched_surface = positive_surface
                surface_negated = (
                    _is_negated_verb(positive_surface.split()[-1])
                    if positive_surface.split()
                    else False
                )
            elif negated_surface and _word_present(clause, negated_surface):
                matched_surface = negated_surface
                surface_negated = True
            if matched_surface is None:
                continue
            saw_predicate = True
            if not _word_present(clause, subject_norm):
                continue
            if object_norm is not None and not _word_present(clause, object_norm):
                continue
            # Saturation guard: remove the relation terms; every leftover token must
            # be a function word or a negation marker, else the clause could bind an
            # alternative argument and the relation is not deterministically grounded.
            residual = clause
            for term in (subject_norm, matched_surface, object_norm):
                if term:
                    residual = residual.replace(term, " ")
            leftover = [t for t in residual.split() if t]
            allowed = (
                ARABIC_SCRIPT_STOPWORDS | PERSIAN_STANDALONE_NEGATIVES | _ARABIC_STANDALONE_NEG
            )
            if not all(t in allowed or _is_negated_verb(t) for t in leftover):
                continue
            clause_negated = surface_negated or _clause_negators(tokens)
            return GroundingOutcome(clause=clause, negated=clause_negated)
        if not saw_predicate:
            return GroundingOutcome.fail("predicate_not_in_quote")
        return GroundingOutcome.fail("relation_not_grounded_in_one_clause")


class RefuseEngine:
    """No sound deterministic strategy for this script — refuse (fail closed)."""

    version = "refuse-1.0.0"

    def __init__(self, reason: str) -> None:
        self._reason = reason

    def ground(
        self,
        quote_norm: str,
        subject_norm: str,
        predicate_norm: str,
        object_norm: str | None,
    ) -> GroundingOutcome:
        return GroundingOutcome.fail(self._reason)


LATIN_ENGINE = LatinSVOEngine()
ARABIC_ENGINE = ArabicCopresenceEngine()

#: Every supported language's negation words, merged (Latin floor + Persian + Arabic
#: standalone negators). One shared source of truth for callers that need the
#: negation vocabulary — e.g. the sentential-negation check in
#: :mod:`app.memory_claims.lang.assertion_guard`.
NEGATION_FLOOR: frozenset[str] = (
    _LATIN_NEGATION_WORDS | PERSIAN_STANDALONE_NEGATIVES | _ARABIC_STANDALONE_NEG
)
