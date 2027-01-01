"""Contradiction detection — owner-scoped, engine-neutral, threshold-driven.

A verdict is a pure function of two :class:`Claim` values: their owner scope,
their embedding space, their subjects, and their asserted values. It reads
nothing an Engine produced beyond the stored claim fields, so swapping the
Engine that generated the claims cannot change a verdict (ADR-0043 ND-02). It
branches on *thresholds*, never on a named domain — there is no ``if subject ==
"city"`` anywhere here (ND-05).

Rules, in order:

1. **Scope gate.** Two claims in different owner scopes are not a contradiction
   — two users may hold legitimately different beliefs (ND-09). Different
   embedding spaces are incommensurable (ADR-0042), so similarity between them
   is not computed.
2. **Subject match.** The claims must be about the *same subject* to at least
   the subject-match floor: an exact normalised-key match scores ``1.0``;
   otherwise the cosine similarity of their embeddings. Below the floor they are
   different claims, not a contradiction.
3. **Value conflict.** Given a subject match, the claims contradict when they
   assert different normalised values, or opposite polarity on the same value.
   Identical value and polarity is agreement, not contradiction.
4. **Confidence floor.** A contradiction whose confidence is below the floor is
   *held for review*, never auto-applied (ND-08).

Direction (which claim is superseded) is temporal: the later ``occurred_at``
becomes current, the earlier is superseded. When timestamps are equal or
missing, direction is left to the caller and both ids are reported.
"""

from __future__ import annotations

from app.memory.contradiction.types import (
    Claim,
    ContradictionVerdict,
    cosine_similarity,
    default_confidence_floor,
    default_subject_match_floor,
    normalize,
)


def _subject_similarity(a: Claim, b: Claim) -> float:
    """1.0 for an exact normalised-subject match, else embedding cosine."""
    if normalize(a.subject) == normalize(b.subject) and normalize(a.subject) != "":
        return 1.0
    return cosine_similarity(a.embedding, b.embedding)


def _values_conflict(a: Claim, b: Claim) -> bool:
    """True when the two claims assert incompatible things about one subject."""
    same_value = normalize(a.value) == normalize(b.value)
    if a.polarity != b.polarity:
        # Opposite polarity on the same value is a direct negation; opposite
        # polarity on different values still disagrees about the subject.
        return True
    # Same polarity: a conflict only if the asserted values differ.
    return not same_value


def _order(a: Claim, b: Claim) -> tuple[Claim, Claim]:
    """Return (superseded, superseding) by ``occurred_at``; older is superseded."""
    if a.occurred_at is not None and b.occurred_at is not None:
        return (a, b) if a.occurred_at <= b.occurred_at else (b, a)
    return (a, b)


def detect(
    new_claim: Claim,
    existing_claim: Claim,
    *,
    confidence_floor: float | None = None,
    subject_match_floor: float | None = None,
) -> ContradictionVerdict:
    """Compare two claims and return a typed verdict.

    ``new_claim`` is the incoming assertion; ``existing_claim`` is a stored
    candidate. The result names which id would be superseded (the older) and
    which would supersede (the newer), but applies nothing.
    """
    floor = default_confidence_floor() if confidence_floor is None else confidence_floor
    subject_floor = (
        default_subject_match_floor() if subject_match_floor is None else subject_match_floor
    )

    if not new_claim.same_owner_scope(existing_claim):
        return ContradictionVerdict(
            contradicts=False,
            confidence=0.0,
            reason="different owner scope: not a contradiction",
        )

    if not new_claim.same_embedding_space(existing_claim):
        return ContradictionVerdict(
            contradicts=False,
            confidence=0.0,
            reason=("different embedding spaces are incommensurable; " "similarity not computed"),
        )

    similarity = _subject_similarity(new_claim, existing_claim)
    if similarity < subject_floor:
        return ContradictionVerdict(
            contradicts=False,
            confidence=0.0,
            reason="different subjects: below subject-match floor",
            subject_similarity=similarity,
        )

    if not _values_conflict(new_claim, existing_claim):
        return ContradictionVerdict(
            contradicts=False,
            confidence=similarity,
            reason="same subject, same assertion: agreement, not contradiction",
            subject_similarity=similarity,
        )

    superseded, superseding = _order(existing_claim, new_claim)
    confidence = similarity
    held = confidence < floor
    reason = (
        "contradiction held for review: confidence below floor"
        if held
        else "contradiction detected above confidence floor"
    )
    return ContradictionVerdict(
        contradicts=True,
        confidence=confidence,
        reason=reason,
        held_for_review=held,
        subject_similarity=similarity,
        superseded_id=superseded.id,
        superseding_id=superseding.id,
    )


def find_contradictions(
    new_claim: Claim,
    candidates: list[Claim],
    *,
    confidence_floor: float | None = None,
    subject_match_floor: float | None = None,
) -> list[ContradictionVerdict]:
    """Detect contradictions between ``new_claim`` and each candidate.

    Returns only the verdicts that are contradictions (held or not), so a caller
    can apply the confident ones and surface the held ones. Order follows the
    input candidates.
    """
    verdicts: list[ContradictionVerdict] = []
    for candidate in candidates:
        if candidate.id == new_claim.id:
            continue
        verdict = detect(
            new_claim,
            candidate,
            confidence_floor=confidence_floor,
            subject_match_floor=subject_match_floor,
        )
        if verdict.contradicts:
            verdicts.append(verdict)
    return verdicts


__all__ = ["detect", "find_contradictions"]
