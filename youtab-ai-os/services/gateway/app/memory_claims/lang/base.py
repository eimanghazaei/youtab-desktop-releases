"""Core types for the extensible language-processing registry (Owner language
correction, 2026-09-07).

The Owner's priority correction requires that language support be **extensible**
and **capability-honest**: adding a language must not rewrite the Memory-Claims
state machine, and every language declares an honest capability status rather
than hiding behind a blanket rejection. This module defines the small, uniform
vocabulary the :mod:`app.memory_claims.extraction.validation` state machine
speaks to every language through:

* :class:`CapabilityStatus` — the honest per-language status the Owner mandates.
* :class:`GroundingStrategy` — the sound relation-grounding family for a script.
* :class:`GroundingOutcome` — what a grounding engine reports back: the grounding
  clause (or ``None`` with a machine reason), and the polarity it observed in that
  clause (``negated`` / ``ambiguous``). Polarity lives WITH grounding because in a
  bound-negation language (Persian) the negation changes the verb surface, so it
  cannot be checked as an afterthought on an already-chosen clause.
* :class:`GroundingEngine` — the provider-neutral interface. A language profile
  points at one engine; adding a Latin language reuses the shared Latin engine and
  needs no engine at all. Language processing is **never** Memory authority:
  PostgreSQL and the governed claim state remain canonical — an engine only decides
  whether an untrusted candidate is deterministically grounded in its source.
* :class:`LanguageProfile` — the versioned capability record per locale.

Security invariant (reaffirmed): the candidate's declared ``locale`` is untrusted
Engine output. It may only ever ADD safety (select a stricter grounding engine,
add ambiguity) — it may never NARROW a check. The grounding engine is therefore
selected from the quote's **script**, not from the declared locale, and negation
is detected with a cross-lingual floor. See :mod:`.grounding`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class CapabilityStatus(str, Enum):
    """Honest per-language capability status (Owner correction §10).

    Ordered from strongest to weakest. ``PRODUCTION_COMPLETE`` means the language
    has a sound deterministic component AND sustained balanced evidence (positive
    controls, negatives, adversarial). ``SUPPORTED_WITH_LIMITATIONS`` means a sound
    component with documented residual gaps. ``PARTIAL_FAIL_CLOSED`` means the
    language is only protected by fail-closed rejection with little usable accept
    capability. ``UNSUPPORTED_FAIL_CLOSED`` means no sound strategy exists and the
    language is refused. ``NOT_MEASURED`` means no evidence has been captured yet.
    """

    PRODUCTION_COMPLETE = "PRODUCTION_COMPLETE"
    SUPPORTED_WITH_LIMITATIONS = "SUPPORTED_WITH_LIMITATIONS"
    PARTIAL_FAIL_CLOSED = "PARTIAL_FAIL_CLOSED"
    UNSUPPORTED_FAIL_CLOSED = "UNSUPPORTED_FAIL_CLOSED"
    NOT_MEASURED = "NOT_MEASURED"


class GroundingStrategy(str, Enum):
    """The sound relation-grounding family a language's script requires."""

    LATIN_SVO = "latin_svo"
    ARABIC_COPRESENCE = "arabic_copresence"
    REFUSE = "refuse"


@dataclass(frozen=True, slots=True)
class GroundingOutcome:
    """The result of grounding a relation in a quote.

    ``clause`` is the single clause that grounds subject → predicate → object, or
    ``None`` when the relation is not grounded (``reason`` is the stable
    machine-readable failure). When grounded, ``negated`` reports the polarity the
    engine observed in that clause and ``ambiguous`` marks a polarity a
    deterministic engine cannot resolve (fail closed) — in which case ``reason``
    carries the ambiguity code.
    """

    clause: str | None
    negated: bool = False
    ambiguous: bool = False
    reason: str = ""

    @classmethod
    def fail(cls, reason: str) -> GroundingOutcome:
        return cls(clause=None, reason=reason)

    @classmethod
    def unresolved(cls, clause: str, reason: str) -> GroundingOutcome:
        """Grounded, but polarity is genuinely ambiguous — fail closed."""

        return cls(clause=clause, ambiguous=True, reason=reason)


class GroundingEngine(Protocol):
    """Provider-neutral relation-grounding interface.

    An engine receives already-normalized (folded) text and reports a
    :class:`GroundingOutcome`. It never mutates state and never decides activation
    — it only answers "is this relation deterministically grounded in this quote,
    and with what polarity?". The Memory/Claim state in PostgreSQL stays canonical.
    """

    #: Engine identity + version, recorded in evidence artifacts.
    version: str

    def ground(
        self,
        quote_norm: str,
        subject_norm: str,
        predicate_norm: str,
        object_norm: str | None,
    ) -> GroundingOutcome: ...


@dataclass(frozen=True, slots=True)
class LanguageProfile:
    """A versioned capability record for one canonical locale.

    The registry (:mod:`.registry`) maps each Canon locale to one profile. A
    profile is data + a pointer to a shared grounding engine; adding a language is
    adding a profile, never editing the validation state machine.
    """

    locale: str
    tier: int
    version: str
    status: CapabilityStatus
    strategy: GroundingStrategy
    engine: GroundingEngine
    #: Versioned semantic qualifier-dimension vocabulary (closed set). A qualifier
    #: whose KEY is here AND whose VALUE grounds in the relation clause is admitted;
    #: anything else fails closed. Empty means no grounded qualifiers for this locale.
    qualifier_dimensions: frozenset[str]
    notes: str = ""

    @property
    def is_groundable(self) -> bool:
        return self.strategy is not GroundingStrategy.REFUSE
