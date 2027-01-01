"""Feature flags, versioned policy generations and bounded limits for ADR-0068.

Every capability this ADR adds is **independently controlled and defaults OFF**
(design companion, "Failure and rollback invariants"; authorization prompt
§5.11). With every flag off the runtime behaves exactly as it did before this
change: the write hook is a no-op, no job is enqueued, no worker consumes, no
claim is recalled and nothing is projected.

Flags are read from the environment on every call (the same idiom as
``app.knowledge.federation.federation_enabled`` and
``app.memory.outbox_worker.memory_outbox_worker_enabled``) so a test or an
operator can flip one without a process restart, and so rollback is a
configuration change rather than a deploy. Integer/float knobs are parsed
empty-safe: a variable that is *declared but empty* in compose must not crash
boot, so an unparseable or blank value falls back to the documented default.

No provider or model name appears here; the extraction Engine is selected only
by the Simorgh router (:mod:`app.memory_claims.extraction.router`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

_TRUE = frozenset({"1", "true", "yes", "on"})


def _flag(name: str, *, default: bool = False) -> bool:
    """A boolean env flag, defaulting OFF and fail-closed on anything unexpected."""

    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in _TRUE


def _int(name: str, default: int, *, minimum: int = 0) -> int:
    """An int env knob; blank/unparseable falls back to the default, clamped to
    ``minimum`` so a hostile value cannot disable a bound."""

    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return value if value >= minimum else minimum


def _float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return value if value >= minimum else minimum


# --- Independent feature flags (all default OFF) --------------------------------


def extraction_enabled() -> bool:
    """Gate the deterministic eligibility check and job enqueue in the write path.

    OFF => the source-memory write is byte-for-byte the pre-ADR-0068 write.
    """

    return _flag("MEMORY_CLAIMS_EXTRACTION_ENABLED")


def worker_enabled() -> bool:
    """Gate the durable extraction worker's consumption of queued jobs."""

    return _flag("MEMORY_CLAIMS_WORKER_ENABLED")


def recall_enabled() -> bool:
    """Gate claim-level Recall over ACTIVE assertions. OFF => ordinary Recall
    is unchanged and never reads the claim substrate."""

    return _flag("MEMORY_CLAIMS_RECALL_ENABLED")


def projection_enabled() -> bool:
    """Gate delivery of ACTIVE assertions to Qdrant/Graph/federation."""

    return _flag("MEMORY_CLAIMS_PROJECTION_ENABLED")


def erasure_propagation_enabled() -> bool:
    """Gate recording a durable claim-erasure event when a source is forgotten.

    Enabled whenever its own flag is set OR extraction is enabled — so it is
    IMPOSSIBLE to create claims (extraction on) while a source-forget silently
    records no erasure event and orphans them. The dedicated flag additionally
    lets an operator keep erasure propagation on after extraction has been turned
    off (so already-extracted claims are still cleaned up on forget), which is why
    it is kept as a separate switch rather than only reading ``extraction_enabled``.
    """

    return _flag("MEMORY_CLAIMS_ERASURE_ENABLED") or extraction_enabled()


def require_semantic_embedding() -> bool:
    """Whether the claim path must refuse a non-semantic (hash) embedding provider.

    A claim projected into Qdrant with a *hash* vector is retrievably worthless —
    recall becomes effectively random — so activating the feature against a hash
    provider is a silent production defect, not a graceful degradation
    (production-evidence blocker 3). This gate makes the claim workers **fail
    closed**: when it is on and the resolved provider is non-semantic, the worker
    refuses readiness and never embeds a claim with a hash vector.

    Default: required in a production-like environment (``APP_ENV=production``),
    off otherwise so the unit suites — which deliberately run the deterministic
    hash provider — are unaffected. An explicit
    ``MEMORY_CLAIMS_REQUIRE_SEMANTIC_EMBEDDING`` overrides in either direction.
    """

    raw = os.environ.get("MEMORY_CLAIMS_REQUIRE_SEMANTIC_EMBEDDING")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in _TRUE
    return os.environ.get("APP_ENV", "").strip().lower() == "production"


@dataclass(frozen=True, slots=True)
class WorkerTopology:
    """Per-stage worker concurrency for the supervised claim-worker pool.

    The deployed process runs each stage in its *own* set of threads (not one
    sequential loop), so a slow extraction Engine call can never starve embedding,
    reconciliation, erasure or projection (production-evidence blocker 2). These
    defaults are the exact topology the production-evidence campaign drives, so
    the measured reliability topology equals the deployed one. Every value is
    env-overridable and clamped to a sane minimum.
    """

    extraction: int
    embedding: int
    projection: int
    erasure: int
    reconcile: int


def worker_topology() -> WorkerTopology:
    """Load the per-stage worker counts from the environment (empty-safe)."""

    return WorkerTopology(
        extraction=_int("MEMORY_CLAIMS_EXTRACTION_WORKERS", 4, minimum=1),
        embedding=_int("MEMORY_CLAIMS_EMBEDDING_WORKERS", 2, minimum=1),
        projection=_int("MEMORY_CLAIMS_PROJECTION_WORKERS", 2, minimum=1),
        erasure=_int("MEMORY_CLAIMS_ERASURE_WORKERS", 2, minimum=1),
        reconcile=_int("MEMORY_CLAIMS_RECONCILE_WORKERS", 1, minimum=1),
    )


# --- Versioned, server-owned policy generations --------------------------------
#
# The deterministic gate and the extraction contract are versioned so a change in
# behaviour is recorded on every job and assertion, and so a source can be
# re-extracted deterministically under a new generation without colliding with
# the old one (the idempotency key includes both, see fingerprint.py).


def eligibility_policy_generation() -> int:
    return _int("MEMORY_CLAIMS_ELIGIBILITY_POLICY_GENERATION", 1, minimum=1)


def schema_generation() -> int:
    return _int("MEMORY_CLAIMS_SCHEMA_GENERATION", 1, minimum=1)


def extraction_purpose_name() -> str:
    """The cognitive purpose string the router resolves an Engine for.

    A constant, never a provider or model. Kept here so the same name is used by
    the router, the derivation provenance and the tests, and can never drift.
    """

    return "memory_claim_extraction"


@dataclass(frozen=True, slots=True)
class ClaimLimits:
    """Bounded resource limits for the optional derivation path.

    Every value has a conservative default and is env-overridable. Backpressure
    throttles optional derivation; it never rejects an authorized canonical
    Memory write.
    """

    #: Minimum source length (characters) below which extraction is never useful.
    min_source_chars: int
    #: Maximum source length handed to an Engine, to bound token cost and DoS.
    max_source_chars: int
    #: Maximum assertions accepted from one source; excess output is rejected.
    max_assertions_per_source: int
    #: Bounded extraction attempts before a job is TERMINAL_FAILED.
    max_attempts: int
    #: Worker lease duration; a crashed worker's job is reclaimable after this.
    lease_seconds: int
    #: Per-tenant in-flight job ceiling (fairness / backpressure).
    per_tenant_inflight: int
    #: Wall-clock bound on a single extraction provider call.
    provider_call_seconds: float
    #: Deterministic-gate wall-clock budget (kept tiny; it is not model work).
    gate_budget_ms: int


def limits() -> ClaimLimits:
    """Load the current limits from the environment (empty-safe)."""

    return ClaimLimits(
        min_source_chars=_int("MEMORY_CLAIMS_MIN_SOURCE_CHARS", 24, minimum=1),
        max_source_chars=_int("MEMORY_CLAIMS_MAX_SOURCE_CHARS", 8000, minimum=1),
        max_assertions_per_source=_int("MEMORY_CLAIMS_MAX_ASSERTIONS_PER_SOURCE", 32, minimum=1),
        max_attempts=_int("MEMORY_CLAIMS_MAX_ATTEMPTS", 5, minimum=1),
        lease_seconds=_int("MEMORY_CLAIMS_LEASE_SECONDS", 300, minimum=1),
        per_tenant_inflight=_int("MEMORY_CLAIMS_PER_TENANT_INFLIGHT", 64, minimum=1),
        provider_call_seconds=_float("MEMORY_CLAIMS_PROVIDER_CALL_SECONDS", 30.0, minimum=0.1),
        gate_budget_ms=_int("MEMORY_CLAIMS_GATE_BUDGET_MS", 5, minimum=1),
    )
