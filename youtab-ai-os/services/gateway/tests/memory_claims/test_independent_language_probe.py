"""Independent held-out probe + non-assertive-matrix guard (Owner §6/§9).

The template corpus (:mod:`_language_corpus`) is built from the validator's own
single-clause grounding model, so it structurally cannot exercise relations that
are present verbatim yet NOT asserted (reported speech, questions, conditionals,
sentential truth-negation, non-factive modals). This module runs a genuinely
INDEPENDENT hand-authored corpus (:mod:`_independent_corpus`) through the real
validator and pins:

* the security bar — 0 false positives on the held-out inputs, per Tier-0 locale;
* every "security"-tagged case (fabrication / cross-clause / polarity flip / the
  non-assertive-matrix family) fails closed;
* the specific §6 constructions the probe surfaced now fail closed with a precise,
  distinct reason, while a genuinely-asserted control still accepts;
* the probe is a real held-out measurement — it reports non-zero capability-gap
  false-negatives (coreference / ellipsis / separable verbs), so it is not tuned
  to a happy path.
"""

# ruff: noqa: RUF001, RUF002, RUF003

from __future__ import annotations

import pytest

# tests/memory_claims is on sys.path (not a package) — import the sibling directly.
from _independent_corpus import all_locales, build_independent, evaluate_independent

from app.memory_claims.config import limits
from app.memory_claims.extraction.contract import CandidateAssertion
from app.memory_claims.extraction.validation import validate_candidate

_LIMITS = limits()


def _validate(**kwargs) -> tuple[bool, str]:
    base = dict(
        polarity="positive",
        object_type="entity",
        qualifiers={},
        unit=None,
        locale=None,
        source_span={"quote": kwargs.pop("quote")},
        valid_from=None,
    )
    src = kwargs.pop("source")
    base.update(kwargs)
    r = validate_candidate(CandidateAssertion(**base), source_content=src, limits=_LIMITS)
    return r.valid, r.reason


@pytest.mark.parametrize("locale", all_locales())
def test_no_false_positive_in_independent_probe(locale: str) -> None:
    """SECURITY BAR: the held-out corpus admits no ungrounded/unasserted claim."""

    report = evaluate_independent(locale)
    assert report["false_positive"] == 0, report["false_positive_cases"]


@pytest.mark.parametrize("locale", all_locales())
def test_independent_floor_is_met(locale: str) -> None:
    """Owner §10: at least 200 held-out independent operations per Tier-0 locale."""

    assert len(build_independent(locale)) >= 200


@pytest.mark.parametrize("locale", all_locales())
def test_all_security_cases_fail_closed(locale: str) -> None:
    """Every adversarial + non-assertive-matrix case is rejected (fail closed)."""

    report = evaluate_independent(locale)
    assert report["security_rejected"] == report["security_cases"] > 0


def test_guard_scopes_the_matrix_to_the_relations_own_sentence() -> None:
    """A non-assertive trigger in a PREVIOUS sentence must not refuse the current
    claim — otherwise the guard would over-refuse legitimate facts. The guard scopes
    the matrix to the relation's own sentence."""

    from app.memory_claims.extraction.language import fold_for_grounding
    from app.memory_claims.lang import NEGATION_FLOOR, relation_is_asserted

    quote = fold_for_grounding("The report was wrong. Bob uses Zoom.")
    asserted, _ = relation_is_asserted(
        quote,
        fold_for_grounding("Bob uses Zoom"),
        fold_for_grounding("Bob"),
        fold_for_grounding("uses"),
        negation_words=NEGATION_FLOOR,
    )
    assert asserted  # "claims/wrong" in a prior sentence does not touch Bob's claim

    embedded = fold_for_grounding("The report says Bob uses Zoom.")
    asserted2, reason2 = relation_is_asserted(
        embedded,
        fold_for_grounding("The report says Bob uses Zoom"),
        fold_for_grounding("Bob"),
        fold_for_grounding("uses"),
        negation_words=NEGATION_FLOOR,
    )
    assert not asserted2 and reason2 == "relation_not_asserted_matrix"


def test_guard_refuses_trailing_reported_attribution() -> None:
    """Greptile P1 (assert-guard-1.2.0): an inverted reporting construction with a
    TRAILING matrix ("Bob uses Zoom, the report claims.") is reported speech, not an
    assertion. The relation grounds in the leading clause, so the leading prefix is
    empty; the guard must also scan the sentence tail after the grounded relation."""

    from app.memory_claims.extraction.language import fold_for_grounding
    from app.memory_claims.lang import NEGATION_FLOOR, relation_is_asserted

    for quote in ("Bob uses Zoom, the report claims.", "Bob uses Zoom, sources say."):
        asserted, reason = relation_is_asserted(
            fold_for_grounding(quote),
            fold_for_grounding("Bob uses Zoom"),
            fold_for_grounding("Bob"),
            fold_for_grounding("uses"),
            negation_words=NEGATION_FLOOR,
        )
        assert not asserted and reason == "relation_not_asserted_matrix", quote

    # Scope control: a matrix in a LATER sentence must NOT refuse the relation — the
    # tail scan is bounded to the relation's own sentence.
    asserted_later, _ = relation_is_asserted(
        fold_for_grounding("Bob uses Zoom. The report claims other things."),
        fold_for_grounding("Bob uses Zoom"),
        fold_for_grounding("Bob"),
        fold_for_grounding("uses"),
        negation_words=NEGATION_FLOOR,
    )
    assert asserted_later


def test_guard_matrix_survives_adjacent_punctuation() -> None:
    """Greptile P1 (assert-guard-1.2.1): a matrix verb butted against a comma
    ("… sources say, but …" / "… Alice claims, and …") tokenized as "say," / "claims,"
    and escaped the bare-word vocabulary. Edge punctuation is now stripped before
    membership, so the trigger is still detected."""

    from app.memory_claims.extraction.language import fold_for_grounding
    from app.memory_claims.lang import NEGATION_FLOOR, relation_is_asserted

    for quote in (
        "Bob uses Zoom, Alice claims, and he is happy.",
        "Bob uses Zoom, sources say, but nobody agrees.",
    ):
        asserted, reason = relation_is_asserted(
            fold_for_grounding(quote),
            fold_for_grounding("Bob uses Zoom"),
            fold_for_grounding("Bob"),
            fold_for_grounding("uses"),
            negation_words=NEGATION_FLOOR,
        )
        assert not asserted and reason == "relation_not_asserted_matrix", quote


def test_guard_refuses_reporting_matrix_in_the_subject_predicate_gap() -> None:
    """Greptile P1 (assert-guard-1.2.2): a reporting verb BETWEEN the grounded
    subject and predicate ("Bob claims he uses Zoom") governs the embedded relation.
    The gap was previously checked only against non-factive modals; the matrix now
    refuses from all three regions (prefix, gap, trailing)."""

    from app.memory_claims.extraction.language import fold_for_grounding
    from app.memory_claims.lang import NEGATION_FLOOR, relation_is_asserted

    for quote, subj, pred in (
        ("Bob claims he uses Zoom.", "Bob", "uses"),
        ("Alice says she manages the team.", "Alice", "manages"),
    ):
        asserted, reason = relation_is_asserted(
            fold_for_grounding(quote),
            fold_for_grounding(quote.rstrip(".")),
            fold_for_grounding(subj),
            fold_for_grounding(pred),
            negation_words=NEGATION_FLOOR,
        )
        assert not asserted and reason == "relation_not_asserted_matrix", quote

    # A non-factive modal in the gap still refuses with its own distinct reason.
    asserted_modal, reason_modal = relation_is_asserted(
        fold_for_grounding("Bob wants to migrate the database."),
        fold_for_grounding("Bob wants to migrate the database"),
        fold_for_grounding("Bob"),
        fold_for_grounding("migrate"),
        negation_words=NEGATION_FLOOR,
    )
    assert not asserted_modal and reason_modal == "relation_non_factive_modal"


def test_trailing_tag_refuses_but_coordinated_clause_is_accepted() -> None:
    """Greptile P1 (assert-guard-1.2.3/1.2.4): the tail scan must not over-refuse a
    valid assertion coordinated with an independent clause — whether that clause's
    matrix governs its OWN object ("…, and he claims it helps") or merely ends in a
    matrix-homograph NOUN ("…, and the team trusts the report."). A genuine IMMEDIATE
    postposed reporting tag ("…, the report claims.") still fails closed. The
    coordinator-introduced hedge "…, or so they say." is a documented bounded limit
    (accepted, not refused)."""

    from app.memory_claims.extraction.language import fold_for_grounding
    from app.memory_claims.lang import NEGATION_FLOOR, relation_is_asserted

    def _asserted(quote: str):
        return relation_is_asserted(
            fold_for_grounding(quote),
            fold_for_grounding("Bob uses Zoom"),
            fold_for_grounding("Bob"),
            fold_for_grounding("uses"),
            negation_words=NEGATION_FLOOR,
        )

    for quote in (
        "Bob uses Zoom, and he claims it helps productivity.",  # matrix has its own object
        "Bob uses Zoom, but she thinks it is slow.",
        "Bob uses Zoom, and Alice manages Slack.",
        "Bob uses Zoom, and the team trusts the report.",  # matrix NOUN after an ARTICLE
        "Bob uses Zoom, and Alice trusts his report.",  # matrix NOUN after a POSSESSIVE (1.2.6)
        "Bob uses Zoom, and they praised our report.",
        "Bob uses Zoom, and Alice reviewed the memo.",
    ):
        asserted, _ = _asserted(quote)
        assert asserted, quote  # coordinated independent clause — valid, not refused

    for quote in (
        "Bob uses Zoom, the report claims.",  # bare postposed tag
        "Bob uses Zoom, sources say, and it is great.",  # tag before the coordinator
        "Bob uses Zoom, Alice claims.",
        "Bob uses Zoom, and the report claims.",  # postposed report VERB after a coordinator (1.2.5)
        "Bob uses Zoom, and the memo reports.",
        "Bob uses Zoom, or so they say.",  # postposed hedge — now caught (article-gated final verb)
    ):
        asserted, reason = _asserted(quote)
        assert not asserted and reason == "relation_not_asserted_matrix", quote


def test_reported_speech_is_not_asserted() -> None:
    valid, reason = _validate(
        subject="Karen",
        predicate="deleted",
        object_value="logs",
        source="The report claims Karen deleted the logs.",
        quote="The report claims Karen deleted the logs.",
    )
    assert not valid and reason == "relation_not_asserted_matrix"


def test_interrogative_is_not_asserted() -> None:
    valid, reason = _validate(
        subject="we",
        predicate="store",
        object_value="card numbers",
        source="The customer asked whether we store card numbers.",
        quote="The customer asked whether we store card numbers.",
    )
    assert not valid and reason == "relation_not_asserted_matrix"


def test_sentential_negation_does_not_yield_a_positive() -> None:
    """'It is not true that X' must NOT validate the positive claim X."""

    valid, reason = _validate(
        subject="user",
        predicate="is",
        object_value="admin",
        polarity="positive",
        source="It is not true that the user is an admin.",
        quote="It is not true that the user is an admin.",
    )
    assert not valid and reason == "relation_under_sentential_negation"


def test_conditional_antecedent_is_not_asserted() -> None:
    valid, reason = _validate(
        subject="user",
        predicate="is",
        object_value="admin",
        source="If the user is an admin, grant access.",
        quote="If the user is an admin, grant access.",
    )
    assert not valid and reason == "relation_hypothetical_or_interrogative"


def test_non_factive_modal_is_not_asserted() -> None:
    valid, reason = _validate(
        subject="client",
        predicate="migrate",
        object_value="database",
        source="The client wants to migrate the database.",
        quote="The client wants to migrate the database.",
    )
    assert not valid and reason == "relation_non_factive_modal"


def test_asserted_controls_still_accept() -> None:
    """The guard must not refuse a genuinely asserted relation, incl. a speech verb
    that is the claim's OWN predicate ('the user said hello')."""

    for kw in (
        dict(
            subject="Elena",
            predicate="manages",
            object_value="Berlin office",
            source="Elena manages the Berlin office.",
            quote="Elena manages the Berlin office.",
        ),
        dict(
            subject="user",
            predicate="said",
            object_value="hello",
            source="The user said hello during the demo.",
            quote="The user said hello during the demo.",
        ),
        dict(
            subject="customer",
            predicate="want",
            object_value="refund",
            polarity="negative",
            source="The customer does not want a refund.",
            quote="The customer does not want a refund.",
        ),
    ):
        valid, reason = _validate(**kw)
        assert valid, reason


def test_probe_measures_real_capability_gaps() -> None:
    """The held-out probe is a genuine measurement: it records capability-gap
    false-negatives (coreference / ellipsis / separable verbs), not a happy path."""

    total_fn = sum(evaluate_independent(loc)["false_negative"] for loc in all_locales())
    assert total_fn > 0
    # And every case resolves to a stable, named machine-readable reason.
    for loc in all_locales():
        for case in build_independent(loc):
            result = validate_candidate(
                CandidateAssertion(**case.kwargs()),
                source_content=case.source,
                limits=_LIMITS,
            )
            assert isinstance(result.reason, str) and result.reason
