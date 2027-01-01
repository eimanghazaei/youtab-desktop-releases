"""The deterministic, server-owned extraction eligibility/necessity gate.

This is the load-bearing guarantee that ordinary Memory stays cheap: it is pure,
bounded and calls **no** Engine, embedding, network or database. It decides only
whether a source Memory is *worth* the optional asynchronous extraction, from
server-owned policy — never from model output, and never inside a way that turns
an ordinary write into inference.

The decision is versioned (:func:`app.memory_claims.config.eligibility_policy_generation`)
and recorded on every job, so a change in policy is auditable and a source can be
re-evaluated under a new generation.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ClaimLimits
from .enums import TrustSource

#: Memory origins that are themselves model output; extracting claims from them
#: would let the system treat its own generations as fresh evidence, so they are
#: never eligible (design companion: correlated/AI material is not independent
#: evidence). Matched case-insensitively against the memory's source string.
_AI_ORIGINS = frozenset({"agent", "tool", "model", "ai", "assistant", "reflection"})

#: The memory kinds a claim may be extracted from. Kept narrow and explicit.
_ELIGIBLE_KINDS = frozenset({"episodic", "semantic"})


@dataclass(frozen=True, slots=True)
class EligibilityDecision:
    eligible: bool
    reason: str
    policy_generation: int


def evaluate_eligibility(
    *,
    source_kind: str,
    source_origin: str,
    content: str | None,
    limits: ClaimLimits,
    policy_generation: int,
) -> EligibilityDecision:
    """Decide, deterministically and cheaply, whether to enqueue extraction.

    Returns a decision with a stable machine-readable ``reason`` for both the
    positive and negative cases; the reason is stored on the job so eligibility
    is observable. This function performs no I/O and no model work.
    """

    text = content or ""
    kind = (source_kind or "").strip().lower()
    origin = (source_origin or "").strip().lower()

    if kind not in _ELIGIBLE_KINDS:
        return EligibilityDecision(False, "kind_not_eligible", policy_generation)
    if origin in _AI_ORIGINS:
        return EligibilityDecision(False, "ai_origin_not_independent", policy_generation)
    stripped = text.strip()
    if len(stripped) < limits.min_source_chars:
        return EligibilityDecision(False, "too_short", policy_generation)
    if not any(character.isalpha() for character in stripped):
        # No words to extract a proposition from (ids, numbers, punctuation only).
        return EligibilityDecision(False, "no_extractable_text", policy_generation)
    return EligibilityDecision(True, "eligible", policy_generation)


def assertion_trust_source(source_origin: str) -> TrustSource:
    """The trust source stamped on an *extracted* assertion.

    Extraction never mints human/verified trust: an assertion inferred by an
    Engine is ``AI_INFERRED`` regardless of the source memory's origin. This is
    the machine guarantee behind "AI material cannot suppress higher trust".
    """

    return TrustSource.AI_INFERRED
