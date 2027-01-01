"""Simorgh authority policy for activating and superseding assertions.

Validation is not activation: an assertion becomes ACTIVE only through a decision
here. The policy is deterministic and trust-aware, and it encodes the ADR-0068
invariants that a lower-trust (in practice AI-inferred) assertion can never
*automatically* supersede a higher-trust one, and that database insertion time,
recency, similarity, confidence, repetition or Agent majority never establish
newer truth. Only real-world valid time, explicit trust and an admissible
authority basis do.

This module is pure decision logic; :mod:`app.memory_claims.supersession` writes
the immutable events the decision calls for. Only Simorgh, via MemoryBus, invokes
it — an Engine never does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .enums import TrustSource, trust_rank


@dataclass(frozen=True, slots=True)
class Candidate:
    """The minimum an activation decision needs about an assertion."""

    assertion_id: str
    fingerprint: str
    trust_source: str
    polarity: str
    object_value: Any
    valid_from: datetime | None = None
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class ActivationOutcome:
    action: str  # "activate" | "reject" | "hold"
    supersede_target_id: str | None
    reason: str
    trust_evaluation: dict[str, Any] = field(default_factory=dict)


def _conflicts(new: Candidate, current: Candidate) -> bool:
    """Two assertions for the same semantic fact conflict when they cannot both
    be true: opposite polarity, or the same polarity with a different value."""

    if new.fingerprint == current.fingerprint:
        return False  # identical assertion — not a conflict, a duplicate.
    if new.polarity != current.polarity:
        return True
    return new.object_value != current.object_value


def decide_activation(new: Candidate, current: Candidate | None) -> ActivationOutcome:
    """Decide what to do with a validated ``new`` assertion given the current
    ACTIVE assertion (if any) for its semantic fact.

    * No current active assertion -> activate.
    * Current is an identical assertion -> hold the duplicate (the active one
      already carries the truth); never a second active row.
    * Conflict, new strictly higher trust -> new supersedes current.
    * Conflict, new strictly lower trust -> reject new (the load-bearing
      invariant: AI-inferred cannot suppress higher trust).
    * Conflict, equal trust, new has a strictly later real-world valid time ->
      new supersedes on valid-time grounds (not recency of insertion).
    * Conflict, equal trust, no decisive valid time -> hold for review; the turn
      degrades with a named reason rather than silently choosing a side.
    """

    if current is None:
        return ActivationOutcome(
            "activate",
            None,
            "no_competing_active",
            {"new_trust": new.trust_source},
        )

    if new.fingerprint == current.fingerprint:
        return ActivationOutcome(
            "hold",
            None,
            "duplicate_of_active",
            {"new_trust": new.trust_source},
        )

    if not _conflicts(new, current):
        # Same fact, compatible, non-identical (e.g. added qualifier). Coexist:
        # activate without superseding. Recall may return both.
        return ActivationOutcome(
            "activate",
            None,
            "compatible_coexists",
            {"new_trust": new.trust_source, "current_trust": current.trust_source},
        )

    new_rank = trust_rank(new.trust_source)
    current_rank = trust_rank(current.trust_source)
    evaluation = {
        "new_trust": new.trust_source,
        "current_trust": current.trust_source,
        "new_rank": new_rank,
        "current_rank": current_rank,
    }

    if new_rank > current_rank:
        return ActivationOutcome(
            "activate", current.assertion_id, "higher_trust_supersedes", evaluation
        )
    if new_rank < current_rank:
        return ActivationOutcome("reject", None, "lower_trust_cannot_supersede", evaluation)

    # Equal trust: decide only on real-world valid time, never insertion time.
    if (
        new.valid_from is not None
        and current.valid_from is not None
        and new.valid_from > current.valid_from
    ):
        return ActivationOutcome(
            "activate", current.assertion_id, "later_valid_time_supersedes", evaluation
        )
    return ActivationOutcome("hold", None, "held_equal_trust_conflict", evaluation)


def can_ai_supersede_higher_trust() -> bool:
    """Documented, test-anchored constant: never.

    Exists so the invariant is expressible as an executable assertion and so a
    future change to the policy has to change this too.
    """

    return False


def ai_trust_is_lowest() -> bool:
    """Both AI tiers rank below every human/imported/verified tier."""

    ai = max(trust_rank(TrustSource.AI_INFERRED), trust_rank(TrustSource.AI_GENERATED))
    human = min(
        trust_rank(TrustSource.USER_DECLARED),
        trust_rank(TrustSource.USER_OBSERVED),
        trust_rank(TrustSource.IMPORTED),
        trust_rank(TrustSource.VERIFIED),
    )
    return ai < human
