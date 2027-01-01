"""Validation of untrusted candidate assertions against their source.

Validation is not activation. A candidate that passes here is only VALIDATED —
structurally sound, **completely grounded**, temporally coherent and within
limits. Activation is a separate Simorgh authority decision.

The load-bearing guarantee is **complete semantic grounding**: an untrusted
Engine controls none of the claim's meaning. Every activated semantic field must
be traceable to exact source evidence, or to a deterministic, versioned rule.

Language handling is delegated to the extensible registry in
:mod:`app.memory_claims.lang` (Owner language correction, 2026-09-07). The
grounding **engine** — Latin SVO ordered, Persian/Arabic co-presence, or a
refusal — is selected from the quote's **script**, because the candidate's
declared ``locale`` is untrusted and may only ADD safety, never select a weaker
engine. The engine reports the single grounding clause and the polarity it
observed there (bound negation, e.g. Persian نمی‌کند, is a morphological fact the
engine resolves — never a bare ``ن``-prefix reject). This module keeps the
untrusted-output field checks, source-span verification, object/qualifier/unit/
temporal grounding and the final polarity decision.

* the ``source_span.quote`` must be a substantive verbatim span of the source;
* the whole relation (subject → predicate → object) must live in ONE clause of
  the quote (:func:`app.memory_claims.lang.engine_for_quote`);
* a **qualifier** is admitted only when its KEY is in the versioned dimension
  vocabulary AND its VALUE grounds in the relation clause; otherwise it fails
  closed. Any **unit** must appear in the source;
* a **temporal** field's year must appear in the relation clause;
* **polarity** must match the clause the engine grounded — a NEGATIVE claim needs
  the engine to have observed a negation, a POSITIVE claim must not be extracted
  from a clause the engine read as negated or ambiguous;
* **locale** must be a well-formed BCP-47-ish tag for a supported language.

A partially grounded candidate is rejected here; it never becomes VALIDATED and
so can never enter activation, supersession, effective-state selection,
embedding, projection or federation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from ..config import ClaimLimits
from ..enums import ObjectType, Polarity
from ..lang import (
    NEGATION_FLOOR,
    QUALIFIER_DIMENSIONS,
    GroundingStrategy,
    LanguageNotSupported,
    engine_for_quote,
    get_profile,
    relation_is_asserted,
)
from .contract import CandidateAssertion
from .language import GROUNDING_RULE_VERSION, fold_for_grounding

# GROUNDING_RULE_VERSION is defined once in .language and re-exported here so
# existing importers keep working.
__all__ = ["GROUNDING_RULE_VERSION", "ValidationResult", "validate_candidate"]

_MAX_FIELD = 512
#: A grounding quote shorter than this is an incidental fragment, not evidence.
_MIN_QUOTE_CHARS = 4

_PII_PATTERNS = (
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),  # email
    re.compile(r"\b(?:\d[ -]?){13,19}\b"),  # card-like number run
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
#: A well-formed locale tag (deterministic normalization tag, not source content).
_LOCALE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
#: Coordinating conjunctions that are homographic with a common preposition in
#: another supported Latin language — Dutch "en"/"of" coordinate two clauses, but
#: "en" is the Spanish/French/Italian preposition "in" and "of" is the English
#: preposition. The grounding engine is selected by SCRIPT (never by the untrusted
#: locale), so it cannot add these to its clause splitter without corrupting the
#: other language. A grounded Latin clause that still spans one of these tokens may
#: therefore be two coordinates the splitter could not separate; grounding a
#: CLAUSE-LOCAL field (a qualifier value, a unit or a temporal year) in it can no
#: longer be proven to land in the relation's OWN coordinate, so it fails closed.
_AMBIGUOUS_LATIN_COORDINATORS = ("en", "of")
#: Object types whose value is free text that must be present verbatim in the
#: quote. BOOLEAN is excluded (its truth is carried by predicate + polarity);
#: JSON is excluded and rejected as ungroundable structured content.
_TEXTUAL_TYPES = frozenset(
    {
        ObjectType.STRING.value,
        ObjectType.ENTITY.value,
        ObjectType.NUMBER.value,
        ObjectType.DATETIME.value,
    }
)


@dataclass(frozen=True, slots=True)
class ValidationResult:
    valid: bool
    reason: str


def _norm(text: str) -> str:
    # NFKC + RTL/joiner strip + Persian/Arabic + digit fold + lowercase + collapse,
    # applied identically to source and every candidate field so joining, bidi
    # controls, orthographic letter variants and digit script cannot smuggle or
    # hide a word. A no-op on plain ASCII, so English is unchanged.
    return fold_for_grounding(text)


def _predicate_norm(predicate: str) -> str:
    """A predicate read as words: ``works_in`` grounds against "works in"."""

    return _norm(predicate.replace("_", " "))


def _word_present(clause: str, term: str) -> bool:
    """Whole-word/phrase presence (Unicode-safe boundaries, so "lack" is not found
    inside "Slack", nor a Persian word inside a longer token)."""

    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", clause) is not None


def _spans_ambiguous_coordinator(clause: str) -> bool:
    """True when the grounded Latin clause still contains a coordinator the
    script-selected splitter could not separate (Dutch ``en``/``of``); a field
    grounded in such a clause cannot be proven to be in the relation's own
    coordinate, so a clause-local field fails closed."""

    return any(_word_present(clause, coord) for coord in _AMBIGUOUS_LATIN_COORDINATORS)


def validate_candidate(
    candidate: CandidateAssertion,
    *,
    source_content: str,
    limits: ClaimLimits,
) -> ValidationResult:
    """Validate one candidate. Returns a stable machine-readable reason on
    failure so rejection is observable and testable."""

    subject = candidate.subject.strip()
    predicate = candidate.predicate.strip()
    if not subject or not predicate:
        return ValidationResult(False, "empty_subject_or_predicate")
    if len(subject) > _MAX_FIELD or len(predicate) > _MAX_FIELD:
        return ValidationResult(False, "field_too_long")
    if _CONTROL.search(subject) or _CONTROL.search(predicate):
        return ValidationResult(False, "control_characters")

    if candidate.object_type not in {member.value for member in ObjectType}:
        return ValidationResult(False, "unsupported_object_type")
    if candidate.polarity not in {member.value for member in Polarity}:
        return ValidationResult(False, "unsupported_polarity")

    # Language gate. Fail closed on a malformed locale or a language the product
    # does not support, BEFORE any grounding. The declared locale is validated for
    # support here (for the capability record / metrics) but does NOT select the
    # grounding engine — that is script-driven below, so an untrusted locale cannot
    # pick a weaker engine.
    locale = candidate.locale.strip() if candidate.locale else None
    if locale and not _LOCALE.match(locale):
        return ValidationResult(False, "bad_locale")
    try:
        get_profile(locale)
    except LanguageNotSupported:
        return ValidationResult(False, "unsupported_language")

    value_text = "" if candidate.object_value is None else str(candidate.object_value)
    if len(value_text) > limits.max_source_chars:
        return ValidationResult(False, "object_value_too_long")
    for pattern in _PII_PATTERNS:
        if pattern.search(value_text) or pattern.search(subject):
            return ValidationResult(False, "pii_in_value")

    source_norm = _norm(source_content)

    # 1. The quote must be a substantive verbatim span of the source.
    span = candidate.source_span or {}
    quote = span.get("quote") if isinstance(span, dict) else None
    if not isinstance(quote, str) or not quote.strip():
        return ValidationResult(False, "missing_source_span")
    if len(quote.strip()) < _MIN_QUOTE_CHARS:
        return ValidationResult(False, "quote_too_short")
    quote_norm = _norm(quote)
    if not quote_norm or quote_norm not in source_norm:
        return ValidationResult(False, "out_of_span")

    # Select the SOUND grounding engine for the quote's script (locale-independent).
    # Han (Chinese) needs a word segmenter (outside this ADR's scope) and every
    # other non-supported script is refused too — fail closed with the engine's
    # own stable reason, before any relation grounding.
    strategy, engine = engine_for_quote(quote)
    if strategy is GroundingStrategy.REFUSE:
        return ValidationResult(False, engine.ground(quote_norm, "", "", None).reason)

    # 2-3. The whole relation (subject → predicate → object) must be grounded in
    #      ONE clause of the quote. The engine enforces the script-appropriate
    #      order/co-presence rule and rejects every cross-clause recombination.
    predicate_norm = _predicate_norm(predicate)
    subject_norm = _norm(subject)
    if subject_norm not in source_norm:
        return ValidationResult(False, "subject_not_in_source")
    if candidate.object_type == ObjectType.JSON.value:
        return ValidationResult(False, "structured_value_not_grounded")

    value_norm: str | None = None
    if candidate.object_type in _TEXTUAL_TYPES:
        value_norm = _norm(value_text)
        if not value_norm:
            return ValidationResult(False, "empty_object_value")
        if not _word_present(quote_norm, value_norm):
            return ValidationResult(False, "object_not_in_quote")
    # BOOLEAN: truth carried by predicate + polarity; no textual value to ground.

    outcome = engine.ground(quote_norm, subject_norm, predicate_norm, value_norm)
    if outcome.clause is None:
        return ValidationResult(False, outcome.reason)
    relation_clause = outcome.clause

    # Grounding proves the relation's tokens are co-present in one clause; it does
    # not prove the source ASSERTS the relation. A relation embedded under an
    # attitude/report verb ("the report claims X"), a conditional/interrogative
    # ("if X", "asked whether X"), a sentential truth-negation ("it is not true
    # that X") or a non-factive modal ("wants to migrate X") is present verbatim but
    # not asserted — admitting it would invent a claim the source did not make (and
    # invert polarity for truth-negation). Fail closed. This only ever ADDS a
    # refusal, so it cannot create a false positive.
    asserted, assert_reason = relation_is_asserted(
        quote_norm, relation_clause, subject_norm, predicate_norm, negation_words=NEGATION_FLOOR
    )
    if not asserted:
        return ValidationResult(False, assert_reason)

    # 4. Qualifiers refine the conflict SLOT identity, so a qualifier's KEY is a
    #    semantic DIMENSION, not free text — and a dimension can only come from a
    #    deterministic, VERSIONED vocabulary. A qualifier is admitted only when its
    #    KEY is in that closed set AND its VALUE grounds (whole-word) in the relation
    #    clause; otherwise it fails closed. This admits genuinely grounded qualifiers
    #    (Owner §9) while an Engine can neither forge a dimension key (not in the
    #    vocabulary) nor a dimension value (not in the evidence).
    for key, value in candidate.qualifiers.items():
        if key not in QUALIFIER_DIMENSIONS:
            return ValidationResult(False, "qualifier_dimension_unsupported")
        if _spans_ambiguous_coordinator(relation_clause):
            return ValidationResult(False, "grounding_across_ambiguous_coordinator")
        value_norm_q = _norm(str(value))
        if not value_norm_q or not _word_present(relation_clause, value_norm_q):
            return ValidationResult(False, "qualifier_value_not_grounded")
    if candidate.unit:
        if _spans_ambiguous_coordinator(relation_clause):
            return ValidationResult(False, "grounding_across_ambiguous_coordinator")
        if not _word_present(relation_clause, _norm(candidate.unit)):
            return ValidationResult(False, "unit_not_grounded")

    # 5. Polarity must match the clause the engine grounded. A polarity the engine
    #    could not resolve (focus adverb + negation, minimiser, hedge) is ambiguous
    #    and fails closed for BOTH polarities rather than admit a false positive or
    #    false negative fact.
    if outcome.ambiguous:
        return ValidationResult(False, outcome.reason)
    has_negation = outcome.negated
    if candidate.polarity == Polarity.NEGATIVE.value and not has_negation:
        return ValidationResult(False, "negation_not_grounded")
    if candidate.polarity == Polarity.POSITIVE.value and has_negation:
        return ValidationResult(False, "polarity_contradicts_quote")

    # 6. Temporal fields: parse, order, and ground each year in the relation's OWN
    #    clause (whole word), not merely somewhere in the source.
    parsed: dict[str, datetime] = {}
    for field_name in ("valid_from", "valid_to", "observed_at"):
        raw = getattr(candidate, field_name)
        if raw is None:
            continue
        try:
            parsed[field_name] = _parse_iso(raw)
        except ValueError:
            return ValidationResult(False, f"bad_{field_name}")
        if _spans_ambiguous_coordinator(relation_clause):
            return ValidationResult(False, "grounding_across_ambiguous_coordinator")
        if not _word_present(relation_clause, str(parsed[field_name].year)):
            return ValidationResult(False, "temporal_not_grounded")
    valid_from = parsed.get("valid_from")
    valid_to = parsed.get("valid_to")
    if valid_from is not None and valid_to is not None and valid_from > valid_to:
        return ValidationResult(False, "valid_from_after_valid_to")

    if candidate.confidence is not None and not (0.0 <= candidate.confidence <= 1.0):
        return ValidationResult(False, "confidence_out_of_range")

    return ValidationResult(True, "valid")


def _parse_iso(value: str) -> datetime:
    text = value.strip().replace("Z", "+00:00")
    return datetime.fromisoformat(text)
