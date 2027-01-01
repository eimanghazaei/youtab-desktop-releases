"""Canonical vocabulary for ADR-0068 structured Memory Claims.

Every value is stored in PostgreSQL as a plain ``String`` guarded by a
``CheckConstraint`` (the repository's established convention — see
``app/memory/models.py`` — chosen over native PostgreSQL enum types because a
native enum cannot be extended or narrowed inside an expand/contract migration
without a table rewrite). The Python side uses ``StrEnum`` so a value compares
equal to its wire string and round-trips through JSON unchanged.

The trust taxonomy mirrors ADR-0024 §29 ("Trust Sources") exactly; the ordering
in :data:`TRUST_RANK` is the machine-checkable form of the ADR-0068 invariant
that ``AI_INFERRED``/``AI_GENERATED`` material can never *automatically* supersede
a higher-trust assertion (design companion, "Bitemporal truth and supersession").
"""

from __future__ import annotations

from enum import StrEnum


class JobState(StrEnum):
    """Lifecycle of a :class:`MemoryClaimExtractionJob`.

    Matches the state machine in the design companion ("Lifecycle and effective
    state"). A job is durable optional work bound to one source generation; it
    never stands in for a claim, so a queued or failed job produces no assertion
    rows.

    ``DEFERRED`` is a durable, queryable holding state for an *eligible* source
    whose extraction job could not be enqueued at write time — per-tenant
    backpressure, or a transient enqueue fault. The extraction worker never claims
    a ``DEFERRED`` job and it does not count as in-flight; the enqueue reconciler
    (:mod:`app.memory_claims.reconcile`) promotes it to ``QUEUED`` when capacity
    returns. It exists so an eligible source can never be committed with no job and
    only a log line (ADR-0068 atomic source/job/audit contract).
    """

    QUEUED = "queued"
    DEFERRED = "deferred"
    RUNNING = "running"
    COMPLETED = "completed"
    RETRYABLE_FAILED = "retryable_failed"
    TERMINAL_FAILED = "terminal_failed"
    CANCELLED = "cancelled"
    ERASED = "erased"


#: Job states from which no further work is attempted.
JOB_TERMINAL_STATES = frozenset(
    {JobState.COMPLETED, JobState.TERMINAL_FAILED, JobState.CANCELLED, JobState.ERASED}
)


class AssertionState(StrEnum):
    """Lifecycle of a :class:`MemoryClaimAssertion`.

    ``VALIDATED`` means structural, grounding, PII, temporal and policy checks
    passed; it is *not* activation. ``ACTIVE`` requires an explicit Simorgh
    authority decision. Only ``ACTIVE`` assertions are eligible for claim-level
    current Recall, vector/graph projection or federation.

    Stored as a materialized ``effective_state`` that is derived from the
    immutable lifecycle/authority/supersession events by the single rule in
    :mod:`app.memory_claims.effective_state`; the column is a performance cache,
    never an independent source of truth.
    """

    EXTRACTED = "extracted"
    VALIDATED = "validated"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    REJECTED = "rejected"
    RETRACTED = "retracted"
    ERASED = "erased"


#: Assertion states that can never re-enter current Recall or projection.
ASSERTION_TERMINAL_STATES = frozenset(
    {AssertionState.REJECTED, AssertionState.RETRACTED, AssertionState.ERASED}
)


class TrustSource(StrEnum):
    """The six ADR-0024 §29 trust sources, spelled as the ADR spells them.

    ``VERIFIED`` covers Owner/system-verified assertions (the design companion's
    ``OWNER_VERIFIED`` is an instance of it). See :data:`TRUST_RANK` for the
    ordering the supersession policy enforces.
    """

    USER_DECLARED = "user_declared"
    USER_OBSERVED = "user_observed"
    IMPORTED = "imported"
    VERIFIED = "verified"
    AI_INFERRED = "ai_inferred"
    AI_GENERATED = "ai_generated"


#: Monotonic trust ranking; higher wins. The only property the ADR-0068
#: invariant depends on is that both AI tiers sit strictly below every
#: human/imported/verified tier, so an AI-derived assertion can never outrank the
#: material a person or the Owner asserted. The relative order of the non-AI
#: tiers is a documented default that an explicit admissible authority decision
#: may override; it is never overridden by confidence, recency or repetition.
TRUST_RANK: dict[TrustSource, int] = {
    TrustSource.VERIFIED: 50,
    TrustSource.USER_DECLARED: 40,
    TrustSource.USER_OBSERVED: 30,
    TrustSource.IMPORTED: 20,
    TrustSource.AI_INFERRED: 10,
    TrustSource.AI_GENERATED: 0,
}

#: The trust sources produced by a generative Engine. Extraction always writes
#: one of these; nothing in the extraction path may mint a higher-trust value.
AI_TRUST_SOURCES = frozenset({TrustSource.AI_INFERRED, TrustSource.AI_GENERATED})


def trust_rank(source: TrustSource | str) -> int:
    """Rank for a trust source, defaulting an unknown value to the floor.

    Fail-closed: an unrecognised value is treated as the least trusted thing
    there is, so a malformed row can never be read as authoritative.
    """

    try:
        return TRUST_RANK[TrustSource(source)]
    except (ValueError, KeyError):
        return -1


class Polarity(StrEnum):
    """Whether an assertion affirms or negates its predicate.

    Negation is first-class so "the user does not use Slack" is a distinct claim
    from "the user uses Slack", and one can supersede the other.
    """

    POSITIVE = "positive"
    NEGATIVE = "negative"
    UNKNOWN = "unknown"


class ObjectType(StrEnum):
    """The type of an assertion's object/value, so a value is never compared
    across incommensurable types."""

    STRING = "string"
    NUMBER = "number"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    ENTITY = "entity"
    JSON = "json"


class SupersessionEventType(StrEnum):
    """Typed, immutable supersession events (ADR-0068 SUP-2).

    A ``REVERSES`` event appends a reference to the event it reverses; it never
    mutates the original event into a "reversed" status. Effective state is
    always the net of the immutable event log.
    """

    SUPERSEDES = "supersedes"
    REVERSES = "reverses"
    RETRACTS = "retracts"


class AuthorityDecision(StrEnum):
    """The Simorgh authority verbs. Only Simorgh, through ``MemoryBus`` and the
    canonical policy, may activate, supersede, retract, share or erase claim
    state; an Engine never can."""

    ACTIVATE = "activate"
    REJECT = "reject"
    SUPERSEDE = "supersede"
    RETRACT = "retract"
    SHARE = "share"
    ERASE = "erase"


class ErrorClass(StrEnum):
    """Why an extraction attempt failed, classifying retryable from terminal.

    ``RETRYABLE`` failures (provider outage, timeout, transient DB error) return
    the job to the queue under bounded attempts; ``TERMINAL`` failures (malformed
    or poisoned output, unsupported content, stale/erased source) never retry.
    """

    NONE = "none"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROVIDER_TIMEOUT = "provider_timeout"
    TRANSIENT_DB = "transient_db"
    INVALID_OUTPUT = "invalid_output"
    UNSUPPORTED_CONTENT = "unsupported_content"
    STALE_SOURCE = "stale_source"
    ERASED_SOURCE = "erased_source"
    POLICY_REFUSED = "policy_refused"
    LEASE_LOST = "lease_lost"


#: Error classes that must never be retried.
TERMINAL_ERROR_CLASSES = frozenset(
    {
        ErrorClass.INVALID_OUTPUT,
        ErrorClass.UNSUPPORTED_CONTENT,
        ErrorClass.STALE_SOURCE,
        ErrorClass.ERASED_SOURCE,
        ErrorClass.POLICY_REFUSED,
    }
)


class ProjectionTarget(StrEnum):
    """A derived, rebuildable store an ACTIVE assertion projects into."""

    QDRANT = "qdrant"
    GRAPH = "graph"
    FEDERATION = "federation"


class ProjectionOp(StrEnum):
    """The convergent intent for a projection outbox row. ``DELETE`` and
    ``UPSERT`` share a deterministic point identity so at-least-once delivery
    converges."""

    UPSERT = "upsert"
    DELETE = "delete"


class OutboxState(StrEnum):
    """Delivery state of a projection/embedding outbox row."""

    PENDING = "pending"
    DELIVERED = "delivered"
    DEAD = "dead"
