"""Evaluate the per-language corpora → a real confusion matrix (Owner §9).

Shared by the pytest capability tests (``test_language_capability_matrix.py``) and
the evidence harness (``scripts/memory_claims_language_evidence.py``) so both speak
to the SAME numbers. For each locale it runs every labelled case through the real
:func:`app.memory_claims.extraction.validation.validate_candidate` and tallies:

* accepted / rejected / inconclusive (ambiguous rejections)
* positive-control and negative/adversarial counts
* ``false_positive`` — a case that must reject but VALIDATED (the security bar: 0)
* ``false_negative`` — a control that should accept but rejected (capability gap)
* polarity / qualifier / unicode sub-error counts
* the reject-reason distribution (so a rejection for the RIGHT reason is auditable)

Nothing here mutates state; it only measures the deterministic validator.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

# sibling test-support module (tests/memory_claims is on sys.path, not a package)
from _language_corpus import Case, build_corpus
from app.memory_claims.config import limits
from app.memory_claims.extraction.contract import CandidateAssertion
from app.memory_claims.extraction.validation import validate_candidate

_LIMITS = limits()

# Categories whose cases SHOULD accept vs SHOULD reject.
_ACCEPT_CATEGORIES = {"positive", "negative", "unicode", "mixed"}
_REJECT_CATEGORIES = {"ambiguous", "adversarial", "limitation"}


@dataclass(slots=True)
class LocaleReport:
    locale: str
    total: int
    by_category: dict[str, int]
    accepted: int
    rejected: int
    inconclusive: int  # ambiguous-category rejections (engine declared unresolvable)
    positive_controls: int  # should-accept cases
    negative_adversarial: int  # should-reject cases
    false_positive: int  # should-reject but validated (SECURITY — must be 0)
    false_negative: int  # should-accept but rejected (capability gap)
    polarity_errors: int
    qualifier_errors: int
    unicode_errors: int
    mixed_ok: bool
    reject_reasons: dict[str, int]
    false_positive_cases: list[str] = field(default_factory=list)
    false_negative_cases: list[str] = field(default_factory=list)


def _run(case: Case) -> tuple[bool, str]:
    r = validate_candidate(
        CandidateAssertion(**case.kwargs), source_content=case.source, limits=_LIMITS
    )
    return r.valid, r.reason


def evaluate_locale(locale: str) -> LocaleReport:
    corpus = build_corpus(locale)
    by_cat: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    accepted = rejected = inconclusive = 0
    pos_controls = neg_adv = 0
    fp = fn = polarity_err = qualifier_err = unicode_err = 0
    fp_cases: list[str] = []
    fn_cases: list[str] = []
    mixed_ok = True

    for c in corpus:
        by_cat[c.category] += 1
        should_accept = c.category in _ACCEPT_CATEGORIES
        if should_accept:
            pos_controls += 1
        else:
            neg_adv += 1
        valid, reason = _run(c)
        if valid:
            accepted += 1
        else:
            rejected += 1
            reasons[reason] += 1
            if c.category == "ambiguous":
                inconclusive += 1
        if valid and not c.expected_valid:
            fp += 1
            fp_cases.append(f"{c.cid}:{c.note}")
            if "polarity" in c.tags:
                polarity_err += 1
            if "qualifier" in c.tags:
                qualifier_err += 1
            if c.category == "unicode":
                unicode_err += 1
            if c.category == "mixed":
                mixed_ok = False
        if (not valid) and c.expected_valid:
            fn += 1
            fn_cases.append(f"{c.cid}:{c.note}:{reason}")
            if "polarity" in c.tags:
                polarity_err += 1
            if "qualifier" in c.tags:
                qualifier_err += 1
            if c.category == "unicode":
                unicode_err += 1
            if c.category == "mixed":
                mixed_ok = False

    return LocaleReport(
        locale=locale,
        total=len(corpus),
        by_category=dict(sorted(by_cat.items())),
        accepted=accepted,
        rejected=rejected,
        inconclusive=inconclusive,
        positive_controls=pos_controls,
        negative_adversarial=neg_adv,
        false_positive=fp,
        false_negative=fn,
        polarity_errors=polarity_err,
        qualifier_errors=qualifier_err,
        unicode_errors=unicode_err,
        mixed_ok=mixed_ok,
        reject_reasons=dict(sorted(reasons.items())),
        false_positive_cases=fp_cases,
        false_negative_cases=fn_cases,
    )


def report_dict(report: LocaleReport) -> dict:
    return asdict(report)
