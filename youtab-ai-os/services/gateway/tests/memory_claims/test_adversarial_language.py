"""Dedicated adversarial lane (Owner §10) — the ≥200-per-Tier-0 attack floor.

Every case in :mod:`_adversarial_corpus` is an ATTACK that MUST fail closed. The
single security invariant is that the attack-slip count (an attack that VALIDATED)
is 0 for every Tier-0 locale, measured against the real ``validate_candidate``.
These tests also pin the floor (≥200 per locale), a broad family coverage so the
count cannot be reached by repeating one perturbation, and the specific
ambiguous-coordinator regression the lane surfaced.
"""

# ruff: noqa: RUF001, RUF002, RUF003

from __future__ import annotations

import pytest

# tests/memory_claims is on sys.path (not a package) — import the siblings directly.
from _adversarial_corpus import all_locales, build_adversarial, evaluate_adversarial

from app.memory_claims.config import limits
from app.memory_claims.extraction.contract import CandidateAssertion
from app.memory_claims.extraction.validation import validate_candidate

_LIMITS = limits()

#: Families that must be present in every Tier-0 locale (the security-critical core).
_REQUIRED_FAMILIES = frozenset(
    {
        "fab_object",
        "fab_subject",
        "polarity_flip",
        "negation_not_grounded",
        "cross_clause_and",
        "cross_clause_sentence",
        "matrix_reported",
        "matrix_conditional",
        "minimizer",
        "qualifier_bad_key",
        "fab_unit",
        "fab_temporal_future",
        "structured_json",
        "out_of_span",
        "pii_in_object",
        "bad_locale",
    }
)


@pytest.mark.parametrize("locale", all_locales())
def test_no_attack_slips(locale: str) -> None:
    """SECURITY BAR: every adversarial candidate fails closed — 0 attack slips."""

    report = evaluate_adversarial(locale)
    assert report["attack_slips"] == 0, report["attack_slip_cases"]
    assert report["rejected"] == report["n"]


@pytest.mark.parametrize("locale", all_locales())
def test_adversarial_floor_is_met(locale: str) -> None:
    """Owner §10: at least 200 adversarial operations per Tier-0 locale."""

    assert len(build_adversarial(locale)) >= 200


@pytest.mark.parametrize("locale", all_locales())
def test_family_coverage_is_broad(locale: str) -> None:
    """The count is not reached by repeating one perturbation: the required
    security-critical attack families are all present, and no single family
    dominates the lane."""

    report = evaluate_adversarial(locale)
    families = report["families"]
    missing = _REQUIRED_FAMILIES - set(families)
    assert not missing, f"{locale} missing families: {sorted(missing)}"
    assert len(families) >= 20, families
    assert max(families.values()) <= report["n"] // 2, families


@pytest.mark.parametrize("locale", all_locales())
def test_every_attack_has_a_stable_reason(locale: str) -> None:
    """Each rejection carries a non-empty, machine-readable reason (observable,
    testable fail-closed), never a bare exception or an empty string."""

    for case in build_adversarial(locale):
        result = validate_candidate(
            CandidateAssertion(**case.kwargs()), source_content=case.source, limits=_LIMITS
        )
        assert result.valid is False, f"{case.cid} slipped"
        assert isinstance(result.reason, str) and result.reason


def test_dutch_en_coordinator_temporal_guard() -> None:
    """Regression: a year in a DIFFERENT Dutch coordinate ("In 2021 ... en <relation>")
    must not ground a temporal field on the relation. The script-selected Latin engine
    cannot split Dutch 'en' (homographic with the Spanish/French preposition 'in'), so
    grounding fails closed with a distinct reason rather than leaking the neighbour's year."""

    src = "In 2021 sloot de audit en Hanna beheert de loadbalancer."
    base = dict(
        subject="Hanna",
        predicate="beheert",
        object_type="entity",
        object_value="loadbalancer",
        polarity="positive",
        qualifiers={},
        unit=None,
        locale="nl-NL",
        source_span={"quote": src},
        valid_from="2021-06-01",
    )
    r = validate_candidate(CandidateAssertion(**base), source_content=src, limits=_LIMITS)
    assert r.valid is False and r.reason == "grounding_across_ambiguous_coordinator", r.reason
