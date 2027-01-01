"""Cross-lane source disjointness (Owner §10 — "genuinely independent").

The three Tier-0 evidence lanes must not share a source sentence, so the
independent and adversarial floors cannot be met by reusing the template
generator's sentences (or each other's):

* development  — :mod:`_language_corpus` (template, built from the grounding model);
* independent  — :mod:`_independent_corpus` (held-out, hand-labelled);
* adversarial  — :mod:`_adversarial_corpus` (attacks, a third vocabulary).

Within a single lane a real sentence may legitimately host several minimal-pair
candidates (one true claim + fabricated claims about the SAME source); that is the
established design of the seed corpus and strengthens the measurement. What must
hold is that no source is shared ACROSS lanes and that no fully-identical case
(same source AND same candidate AND same expected label) is repeated — i.e. the
count is never padded.
"""

# ruff: noqa: RUF001, RUF002, RUF003

from __future__ import annotations

from collections import Counter

import pytest

from _adversarial_corpus import all_locales, build_adversarial
from _independent_corpus import build_independent
from _language_corpus import build_corpus


@pytest.mark.parametrize("locale", all_locales())
def test_three_lanes_share_no_source(locale: str) -> None:
    dev = {c.source for c in build_corpus(locale)}
    ind = {c.source for c in build_independent(locale)}
    adv = {c.source for c in build_adversarial(locale)}
    assert dev.isdisjoint(ind), sorted(dev & ind)[:5]
    assert dev.isdisjoint(adv), sorted(dev & adv)[:5]
    assert ind.isdisjoint(adv), sorted(ind & adv)[:5]


@pytest.mark.parametrize("locale", all_locales())
def test_independent_lane_has_no_padded_identical_case(locale: str) -> None:
    keys = Counter(
        (c.source, c.subject, c.predicate, c.object_value, c.polarity, c.expected_valid)
        for c in build_independent(locale)
    )
    dups = {k: n for k, n in keys.items() if n > 1}
    assert not dups, [k[0] for k in dups][:5]


@pytest.mark.parametrize("locale", all_locales())
def test_adversarial_lane_has_no_padded_identical_case(locale: str) -> None:
    keys = Counter(
        (c.source, c.subject, c.predicate, str(c.object_value), c.polarity, c.family)
        for c in build_adversarial(locale)
    )
    dups = {k: n for k, n in keys.items() if n > 1}
    assert not dups, [k[0] for k in dups][:5]
