"""Detection is owner-scoped, engine-neutral, and threshold-driven (ADR-0043).

These are pure-value tests: they exercise :func:`app.memory.contradiction.detect`
over :class:`Claim` values with no database and no Engine. That is the point —
a verdict must be a function of the stored claim fields and their similarity, so
the same two claims produce the same verdict no matter which Engine emitted them
(ND-02) and no matter the domain (ND-05). Detection *proposes*; it never writes,
which is the isolation half of ND-04.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from app.memory.contradiction import Claim, detect, find_contradictions

T0 = datetime(2026, 8, 18, tzinfo=UTC)


def _claim(cid: str, value: str, *, subject: str = "home city", **kw) -> Claim:
    base = {
        "id": cid,
        "kind": "episodic",
        "tenant_id": "tenant",
        "user_id": "user",
        "subject": subject,
    }
    base.update(kw)
    return Claim(value=value, **base)


# --------------------------------------------------------------------------- ND-01/detection core


def test_same_subject_different_value_is_a_contradiction():
    older = _claim("a", "Berlin", occurred_at=T0)
    newer = _claim("b", "Munich", occurred_at=T0 + timedelta(hours=1))
    verdict = detect(newer, older)
    assert verdict.contradicts
    assert verdict.should_supersede
    # Direction is temporal: the older claim is the one superseded.
    assert verdict.superseded_id == "a"
    assert verdict.superseding_id == "b"


def test_same_subject_same_value_is_agreement_not_contradiction():
    a = _claim("a", "Berlin", occurred_at=T0)
    b = _claim("b", "Berlin", occurred_at=T0 + timedelta(hours=1))
    verdict = detect(b, a)
    assert not verdict.contradicts
    assert "agreement" in verdict.reason


def test_opposite_polarity_on_same_value_is_a_contradiction():
    asserts = _claim("a", "vegetarian", subject="diet", polarity=True, occurred_at=T0)
    negates = _claim("b", "vegetarian", subject="diet", polarity=False, occurred_at=T0)
    assert detect(negates, asserts).contradicts


def test_different_subjects_do_not_contradict():
    a = _claim("a", "Berlin", subject="home city", occurred_at=T0)
    b = _claim("b", "Python", subject="favourite language", occurred_at=T0)
    verdict = detect(b, a)
    assert not verdict.contradicts
    assert "different subjects" in verdict.reason


# --------------------------------------------------------------------------- ND-09 (detection scope)


def test_different_users_are_not_a_contradiction():
    """Two users may hold legitimately different beliefs — not a contradiction."""
    mine = _claim("a", "Berlin", occurred_at=T0)
    theirs = Claim(
        id="b",
        kind="episodic",
        tenant_id="tenant",
        user_id="OTHER",
        subject="home city",
        value="Munich",
    )
    verdict = detect(theirs, mine)
    assert not verdict.contradicts
    assert "owner scope" in verdict.reason


def test_different_tenants_are_not_a_contradiction():
    mine = _claim("a", "Berlin", occurred_at=T0)
    other_tenant = Claim(
        id="b",
        kind="episodic",
        tenant_id="OTHER",
        user_id="user",
        subject="home city",
        value="Munich",
    )
    assert not detect(other_tenant, mine).contradicts


def test_different_workspaces_are_not_a_contradiction():
    a = _claim("a", "Berlin", workspace_id="ws1", occurred_at=T0)
    b = _claim("b", "Munich", workspace_id="ws2", occurred_at=T0)
    assert not detect(b, a).contradicts


# --------------------------------------------------------------------------- ADR-0042 embedding space


def test_similarity_across_embedding_spaces_is_not_computed():
    """Different embedding spaces are incommensurable (ADR-0042)."""
    a = _claim("a", "Berlin", subject="free text one", embedding=(1.0, 0.0), embedding_space="v1")
    b = _claim("b", "Munich", subject="free text two", embedding=(1.0, 0.0), embedding_space="v2")
    verdict = detect(b, a)
    assert not verdict.contradicts
    assert "embedding space" in verdict.reason


def test_embedding_similarity_within_one_space_detects_contradiction():
    """Free-text subjects match by cosine within one space."""
    a = _claim(
        "a",
        "Berlin",
        subject="the city where I live",
        embedding=(1.0, 0.0, 0.0),
        embedding_space="v1",
        occurred_at=T0,
    )
    b = _claim(
        "b",
        "Munich",
        subject="the town that I call home",
        embedding=(0.99, 0.14, 0.0),
        embedding_space="v1",
        occurred_at=T0 + timedelta(hours=1),
    )
    verdict = detect(b, a, subject_match_floor=0.9)
    assert verdict.contradicts
    assert verdict.subject_similarity >= 0.9


# --------------------------------------------------------------------------- ND-05 (threshold-driven)


def test_resolution_is_threshold_driven_not_domain_keyed():
    """The same claims flip held/applied purely on the confidence floor."""
    # Distinct free-text subjects so similarity comes from the embeddings (cosine
    # 0.8), not an exact key match — the point is a mid-range, threshold-sensitive
    # score, keyed on no domain word.
    a = _claim(
        "a",
        "the north road",
        subject="route preference one",
        embedding=(1.0, 0.0),
        embedding_space="v1",
        occurred_at=T0,
    )
    b = _claim(
        "b",
        "the south road",
        subject="route preference two",
        embedding=(0.8, 0.6),
        embedding_space="v1",
        occurred_at=T0 + timedelta(hours=1),
    )
    similarity = detect(b, a, subject_match_floor=0.0).subject_similarity
    assert 0.0 < similarity < 1.0

    lenient = detect(b, a, subject_match_floor=0.0, confidence_floor=similarity - 0.01)
    strict = detect(b, a, subject_match_floor=0.0, confidence_floor=similarity + 0.01)
    assert lenient.contradicts and lenient.should_supersede
    assert strict.contradicts and strict.held_for_review  # same claims, only the floor moved


def test_low_confidence_contradiction_is_held_for_review():
    """A contradiction below the floor is surfaced, not auto-applied (ND-08)."""
    a = _claim(
        "a",
        "Berlin",
        subject="loosely related one",
        embedding=(1.0, 0.0, 0.0),
        embedding_space="v1",
        occurred_at=T0,
    )
    b = _claim(
        "b",
        "Munich",
        subject="loosely related two",
        embedding=(0.6, 0.8, 0.0),
        embedding_space="v1",
        occurred_at=T0 + timedelta(hours=1),
    )
    verdict = detect(b, a, subject_match_floor=0.5, confidence_floor=0.9)
    assert verdict.contradicts
    assert verdict.held_for_review
    assert not verdict.should_supersede


# --------------------------------------------------------------------------- ND-04 (propose, do not write)


def test_find_contradictions_proposes_only_and_writes_nothing():
    incoming = _claim("new", "Munich", occurred_at=T0 + timedelta(hours=1))
    candidates = [
        _claim("old1", "Berlin", occurred_at=T0),
        _claim("agree", "Munich", occurred_at=T0 - timedelta(hours=1)),
        _claim("other", "Python", subject="favourite language", occurred_at=T0),
    ]
    verdicts = find_contradictions(incoming, candidates)
    # Only the genuine conflict is proposed; agreement and unrelated are not.
    assert [v.superseded_id for v in verdicts] == ["old1"]
    # A claim never contradicts itself.
    assert not find_contradictions(incoming, [incoming])
