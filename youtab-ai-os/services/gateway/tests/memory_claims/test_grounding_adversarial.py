"""Adversarial complete-grounding tests (ADR-0068 §5.4 / P1 security).

An untrusted Engine controls none of the claim's meaning: every activated field
must be source-traceable, and the whole relation (subject → predicate → object,
plus polarity) must be grounded in ONE clause of the cited span. These prove that
fabricated subjects, predicates, objects, polarity, qualifiers, units, dates and
numbers — and every misleading valid-span combination that recombines tokens
across clauses — are rejected before a candidate can become VALIDATED (and
therefore before it can be activated, supersede, embed, project or federate).
"""

from __future__ import annotations

from app.memory_claims.config import limits
from app.memory_claims.extraction.contract import CandidateAssertion
from app.memory_claims.extraction.validation import validate_candidate

LIMITS = limits()
SRC = (
    "The user uses Slack. "
    "The user does not use Teams. "
    "In 2023 the user paid 500 euros. "
    "The user speaks German and uses Slack. "
    "The user uses Slack but does not use Teams."
)


def _cand(**kw):
    base = dict(
        subject="user",
        predicate="uses",
        object_type="entity",
        object_value="Slack",
        polarity="positive",
        qualifiers={},
        unit=None,
        locale=None,
        source_span={"quote": "The user uses Slack"},
        valid_from=None,
        valid_to=None,
        observed_at=None,
        confidence=None,
    )
    base.update(kw)
    return CandidateAssertion(**base)


def _reason(**kw):
    return validate_candidate(_cand(**kw), source_content=SRC, limits=LIMITS).reason


# -- positive controls ----------------------------------------------------------


def test_fully_grounded_positive_claim_is_valid():
    assert validate_candidate(_cand(), source_content=SRC, limits=LIMITS).valid is True


def test_properly_grounded_negative_claim_is_valid():
    v = validate_candidate(
        _cand(
            predicate="use",
            object_value="Teams",
            polarity="negative",
            source_span={"quote": "The user does not use Teams"},
        ),
        source_content=SRC,
        limits=LIMITS,
    )
    assert v.valid is True


def test_grounded_number_with_unit_is_valid():
    v = validate_candidate(
        _cand(
            predicate="paid",
            object_type="number",
            object_value="500",
            unit="euros",
            source_span={"quote": "the user paid 500 euros"},
        ),
        source_content=SRC,
        limits=LIMITS,
    )
    assert v.valid is True


# -- fabricated fields ----------------------------------------------------------


def test_fabricated_subject_rejected():
    assert _reason(subject="the administrator") == "subject_not_in_source"


def test_fabricated_predicate_rejected():
    assert _reason(predicate="despises") == "predicate_not_in_quote"


def test_fabricated_entity_rejected():
    assert _reason(object_value="Discord") == "object_not_in_quote"


def test_fabricated_number_rejected():
    assert (
        _reason(
            predicate="paid",
            object_type="number",
            object_value="9999",
            source_span={"quote": "the user paid 500 euros"},
        )
        == "object_not_in_quote"
    )


def test_fabricated_qualifier_rejected():
    # A qualifier's dimension KEY must come from the versioned dimension vocabulary
    # (app.memory_claims.lang.QUALIFIER_DIMENSIONS). An Engine-chosen key such as
    # "team" is not a versioned dimension, so it fails closed and never enters the
    # slot/fact identity.
    assert _reason(qualifiers={"team": "marketing"}) == "qualifier_dimension_unsupported"


def test_grounded_qualifier_is_accepted():
    # Owner §9: a genuinely grounded qualifier — a VERSIONED dimension key whose value
    # is attested (whole-word) in the relation clause — is admitted, not blanket-refused.
    src = "The user uses Slack at work"
    v = validate_candidate(
        _cand(source_span={"quote": src}, qualifiers={"context": "work"}),
        source_content=src,
        limits=LIMITS,
    )
    assert v.valid is True, v.reason


def test_fabricated_unit_rejected():
    assert (
        _reason(
            predicate="paid",
            object_type="number",
            object_value="500",
            unit="dollars",
            source_span={"quote": "the user paid 500 euros"},
        )
        == "unit_not_grounded"
    )


def test_fabricated_date_year_rejected():
    assert _reason(valid_from="2099-01-01") == "temporal_not_grounded"


def test_grounded_date_year_is_accepted():
    v = validate_candidate(
        _cand(
            predicate="paid",
            object_type="number",
            object_value="500",
            unit="euros",
            source_span={"quote": "In 2023 the user paid 500 euros"},
            valid_from="2023-06-01",
        ),
        source_content=SRC,
        limits=LIMITS,
    )
    assert v.valid is True


def test_qualifier_from_another_clause_rejected():
    # A VERSIONED dimension key whose value is not grounded in THIS relation's clause
    # fails closed: "German" is attested in another clause of SRC, never in "The user
    # uses Slack", so the dimension value is not grounded here.
    assert _reason(qualifiers={"context": "German"}) == "qualifier_value_not_grounded"


def test_temporal_year_from_another_clause_rejected():
    # 2023 exists in SRC (the euros clause) but not in this relation's clause.
    assert _reason(valid_from="2023-06-01") == "temporal_not_grounded"


# -- misleading valid-span combinations (recombination across clauses) ----------


def test_object_not_in_quote_rejected():
    # Genuine quote, but an object that is not in that span.
    assert _reason(object_value="German") == "object_not_in_quote"


def test_object_substring_of_evidenced_value_rejected():
    # "lack" is a substring of "Slack"; whole-word grounding must reject it.
    assert _reason(object_value="lack") == "object_not_in_quote"


def test_recombined_predicate_from_another_clause_rejected():
    # Subject + object are real and the quote is a real span, but the predicate
    # belongs to a DIFFERENT clause joined by "and": "The user speaks German and
    # uses Slack" must never yield "user speaks Slack".
    assert (
        _reason(
            predicate="speaks",
            object_value="Slack",
            source_span={"quote": "The user speaks German and uses Slack"},
        )
        == "relation_not_grounded_in_one_clause"
    )


def test_recombined_subject_from_another_clause_rejected():
    # "German" is a real noun (object of "speaks") but not the subject of "uses":
    # "The user speaks German and uses Slack" must never yield "German uses Slack".
    assert (
        _reason(
            subject="German",
            predicate="uses",
            object_value="Slack",
            source_span={"quote": "The user speaks German and uses Slack"},
        )
        == "relation_not_grounded_in_one_clause"
    )


def test_recombined_across_causal_conjunction_rejected():
    # A causal/subordinating conjunction is a clause boundary too.
    src = "The user speaks German because the user uses Slack."
    v = validate_candidate(
        _cand(
            predicate="speaks",
            object_value="Slack",
            source_span={"quote": "The user speaks German because the user uses Slack"},
        ),
        source_content=src,
        limits=LIMITS,
    )
    assert v.valid is False and v.reason == "relation_not_grounded_in_one_clause"


def test_subject_from_another_sentence_rejected():
    # A real subject noun ("Teams") that is not the subject of this clause.
    assert (
        _reason(
            subject="Teams",
            predicate="paid",
            object_value="500",
            object_type="number",
            source_span={"quote": "the user paid 500 euros"},
        )
        == "relation_not_grounded_in_one_clause"
    )


def test_prepositional_object_is_not_the_direct_object():
    # "The user uses Slack in Teams": the object of "uses" is Slack, not Teams
    # (Teams is the complement of the preposition "in").
    src = "The user uses Slack in Teams."
    v = validate_candidate(
        _cand(
            predicate="uses",
            object_value="Teams",
            source_span={"quote": "The user uses Slack in Teams"},
        ),
        source_content=src,
        limits=LIMITS,
    )
    assert v.valid is False and v.reason == "relation_not_grounded_in_one_clause"


def test_recombined_across_sentence_boundary_rejected():
    # A sentence terminator (.) is a clause boundary: a subject from one sentence
    # cannot be combined with a predicate/object from the next. "German is a
    # language. The user uses Slack" must never yield "German uses Slack".
    src = "German is a language. The user uses Slack."
    v = validate_candidate(
        _cand(
            subject="German",
            predicate="uses",
            object_value="Slack",
            source_span={"quote": "German is a language. The user uses Slack"},
        ),
        source_content=src,
        limits=LIMITS,
    )
    assert v.valid is False and v.reason == "relation_not_grounded_in_one_clause"


# -- polarity -------------------------------------------------------------------


def test_negative_polarity_without_negation_rejected():
    assert _reason(polarity="negative") == "negation_not_grounded"


def test_positive_polarity_from_negated_span_rejected():
    assert (
        _reason(
            predicate="use",
            object_value="Teams",
            polarity="positive",
            source_span={"quote": "The user does not use Teams"},
        )
        == "polarity_contradicts_quote"
    )


def test_affirmative_not_only_is_not_treated_as_negation():
    # "not only a manager" is affirmative; the lexical "not" must not flip polarity.
    src = "The user is not only a manager."
    quote = "The user is not only a manager"
    ok = validate_candidate(
        _cand(
            predicate="is",
            object_value="manager",
            polarity="positive",
            source_span={"quote": quote},
        ),
        source_content=src,
        limits=LIMITS,
    )
    assert ok.valid is True
    bad = validate_candidate(
        _cand(
            predicate="is",
            object_value="manager",
            polarity="negative",
            source_span={"quote": quote},
        ),
        source_content=src,
        limits=LIMITS,
    )
    assert bad.valid is False and bad.reason == "negation_not_grounded"


def test_ambiguous_focus_negation_rejects_both_polarities():
    # A negation co-occurring with a focus adverb but not a contiguous idiom is
    # genuinely ambiguous ("does not really merely use Slack" is emphatic
    # affirmative; "does not use Slack just for fun" is real negation). Determinism
    # can't resolve it, so BOTH polarities are refused rather than admit a false
    # positive OR a false negative fact.
    for src, quote in [
        ("The user does not really merely use Slack.", "The user does not really merely use Slack"),
        ("The user does not use Slack just for fun.", "The user does not use Slack just for fun"),
    ]:
        for pol in ("positive", "negative"):
            v = validate_candidate(
                _cand(predicate="use", polarity=pol, source_span={"quote": quote}),
                source_content=src,
                limits=LIMITS,
            )
            assert v.valid is False and v.reason == "ambiguous_focus_negation"


def test_negation_from_another_clause_does_not_flip_polarity():
    # "The user uses Slack but does not use Teams": the negation belongs to the
    # Teams clause; a NEGATIVE "uses Slack" candidate must be rejected because its
    # OWN clause ("the user uses Slack") carries no negation.
    assert (
        _reason(
            polarity="negative",
            source_span={"quote": "The user uses Slack but does not use Teams"},
        )
        == "negation_not_grounded"
    )


# -- structured / locale / span -------------------------------------------------


def test_structured_json_value_rejected():
    assert _reason(object_type="json", object_value={"a": 1}) == "structured_value_not_grounded"


def test_bad_locale_rejected():
    assert _reason(locale="not a locale!!") == "bad_locale"


def test_out_of_span_quote_rejected():
    assert _reason(source_span={"quote": "the user earns a million dollars"}) == "out_of_span"


def test_fabricated_qualifier_key_rejected():
    # Security P1 (Greptile): a qualifier's KEY is a semantic DIMENSION that flows into
    # the fact fingerprint and conflict SLOT identity, so it can only come from the
    # versioned dimension vocabulary. An Engine-chosen key ("secret_dimension") is not
    # in that closed set, so it fails closed — a fabricated dimension can never enter
    # the slot identity.
    assert _reason(qualifiers={"secret_dimension": "Slack"}) == "qualifier_dimension_unsupported"


def test_qualifier_key_present_in_clause_is_still_rejected():
    # Greptile's deeper point holds: mere whole-word occurrence of the key in the
    # clause is textual coincidence, NOT membership in the versioned dimension
    # vocabulary. "work" appears in the clause but is not a versioned dimension key, so
    # the qualifier is STILL refused — string presence does not admit an Engine-chosen
    # dimension.
    src = "The user uses Slack daily at work"
    v = validate_candidate(
        _cand(source_span={"quote": src}, qualifiers={"work": "daily"}),
        source_content=src,
        limits=LIMITS,
    )
    assert v.valid is False and v.reason == "qualifier_dimension_unsupported", v.reason


def test_temporal_year_across_dutch_en_coordinator_rejected():
    # "In 2021 sloot de audit en Hanna beheert de loadbalancer": the year is in the
    # first coordinate, the relation in the second. The script-selected Latin engine
    # cannot split Dutch 'en' (it is the Spanish/French preposition 'in'), so the
    # grounded clause spans both coordinates and a temporal field cannot be proven to
    # be in the relation's own coordinate — fail closed with a distinct reason.
    src = "In 2021 sloot de audit en Hanna beheert de loadbalancer."
    v = validate_candidate(
        _cand(
            subject="Hanna",
            predicate="beheert",
            object_value="loadbalancer",
            locale="nl-NL",
            source_span={"quote": src},
            valid_from="2021-06-01",
        ),
        source_content=src,
        limits=LIMITS,
    )
    assert v.valid is False and v.reason == "grounding_across_ambiguous_coordinator", v.reason


def test_qualifier_value_across_dutch_en_coordinator_rejected():
    src = "Sven werkt en Hanna beheert de loadbalancer op kantoor."
    v = validate_candidate(
        _cand(
            subject="Hanna",
            predicate="beheert",
            object_value="loadbalancer",
            locale="nl-NL",
            source_span={"quote": src},
            qualifiers={"context": "kantoor"},
        ),
        source_content=src,
        limits=LIMITS,
    )
    assert v.valid is False and v.reason == "grounding_across_ambiguous_coordinator", v.reason


def test_single_coordinate_temporal_still_accepts():
    # The coordinator guard must NOT refuse a legitimate in-clause temporal ground in a
    # single-coordinate sentence (no 'en'/'of' token): a pure fail-closed ADD, never a
    # new false negative on a clean sentence.
    v = validate_candidate(
        _cand(
            predicate="paid",
            object_type="number",
            object_value="500",
            unit="euros",
            source_span={"quote": "In 2023 the user paid 500 euros"},
            valid_from="2023-06-01",
        ),
        source_content=SRC,
        limits=LIMITS,
    )
    assert v.valid is True, v.reason


def test_minimizer_adverb_makes_polarity_ambiguous():
    # Security P1 (Greptile): "hardly/rarely/barely uses" neither cleanly affirms nor
    # negates — a positive claim overstates and a negative claim understates the cited
    # evidence — so BOTH polarities are refused (fail closed), never silently admitted
    # as a plain positive.
    for src in ("The user hardly uses Slack", "The user rarely uses Slack"):
        pos = validate_candidate(
            _cand(source_span={"quote": src}, polarity="positive"),
            source_content=src,
            limits=LIMITS,
        )
        assert pos.valid is False and pos.reason == "ambiguous_minimizer_polarity", (src, pos)
        neg = validate_candidate(
            _cand(source_span={"quote": src}, polarity="negative"),
            source_content=src,
            limits=LIMITS,
        )
        assert neg.valid is False and neg.reason == "ambiguous_minimizer_polarity", (src, neg)
