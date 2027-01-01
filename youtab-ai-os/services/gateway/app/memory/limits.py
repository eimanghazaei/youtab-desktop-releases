"""Phase 6.1 — bounded-execution policies for the memory substrate.

Operator-locked at 2026-05-16. These constants encode the hard runtime
guarantees the memory substrate honours. They are NOT optimizations to
be deferred — they are **core engineering invariants**.

Doctrine principle (`COGNITIVE_DOCTRINE.md` §16.4):

> Retrieval correctness + provenance BEFORE vector sophistication.
> Know WHY something is remembered, not just similarity distance.

Operator caution (locked at 2026-05-16):

> The bounded-memory and selective-recall model must reduce noise and
> runtime instability, BUT it must NOT degrade continuity, reasoning
> quality, or long-term contextual intelligence. Important project
> continuity, user preferences, architectural decisions, recurring
> workflows, and high-value historical signals must remain reliably
> recoverable. **The goal is not "minimal memory." The goal is
> "high-signal memory."**

Implementation discipline this module enforces:

1. **Hard runtime bounds** — every limit raises a typed exception
   inheriting :class:`MemoryLimitExceeded` so callers can catch the
   class or specific types.
2. **Configurable via env vars** — every limit resolves through
   :mod:`app.core.limits_policy` from an env var prefixed ``MEMORY_``.
   Each name is declared in ``docker-compose.production.yml``; before
   Owner mandate §7 none of them was, so this claim was false as
   deployed and every value below was a constant in practice. Empty or
   invalid input is treated as UNSET and logged, never read as ``0``;
   the literal ``unbounded`` removes the ceiling.
3. **Per-tenant override surface** — Phase 6.0.9's ``cognitive_layer_flags``
   admin endpoint can flip per-tenant overrides via flag names of the
   form ``memory_limit_override_<limit_name>``. Phase 6.1.6 wires the
   read path.
4. **Audit on every refusal** — every limit-exceeded exception path
   emits an audit row so dashboards can detect "system is over-
   filtering / dropping high-signal memory" patterns.
5. **High-signal preservation defaults** — preferences, architectural
   decisions, project context, and explicit force-persist rows
   bypass the importance threshold. Documented inline below.

Phase 6.1.4 / 6.1.5 / 6.1.6 / 6.1.8 wire the runtime that consults
these constants. Phase 8 observability dashboards expose the metrics
that validate the operator's continuous-validation directive:

* continuity quality
* false-drop rate
* recall usefulness
* long-term preference retention
* project-context persistence
* retrieval relevance under compaction

If any metric drifts, the limits below are tuned — they are
discovered values, not permanent ones.
"""

from __future__ import annotations

from typing import Final

from app.core.limits_policy import resolve_float_required, resolve_int_required
from app.youtab_chat.limits import MAX_MESSAGE_CONTENT_LENGTH

# ---------------------------------------------------------------------------
# Storage caps.
# ---------------------------------------------------------------------------


MAX_ACTIVE_MEMORIES_PER_TENANT: Final[int] = resolve_int_required(
    "MEMORY_MAX_ACTIVE_PER_TENANT",
    default=10_000_000,
    constant="MAX_ACTIVE_MEMORIES_PER_TENANT",
    module="app.memory.limits",
)
"""Hard cap on durable memory rows per tenant.

**Operator-locked at 2026-05-16 (Q3):** 10M is the storage upper
bound, NOT the active-recall window. Active recall windows
(``MAX_RECALL_CANDIDATE_POOL`` + ``MAX_RECALL_FINAL_K``) are bounded
separately.

Tenants approaching the cap trigger warnings via Phase 7.M dashboard
at 70% / 85% / 95% thresholds. Hitting the cap refuses NEW non-
``force_persist`` writes. Critical events + preferences +
architectural decisions ALWAYS persist regardless of the cap (those
paths set ``force_persist=True``).
"""


# ---------------------------------------------------------------------------
# Active recall window — bounded SEPARATELY from storage cap (operator Q3).
# ---------------------------------------------------------------------------


MAX_RECALL_CANDIDATE_POOL: Final[int] = resolve_int_required(
    "MEMORY_MAX_RECALL_CANDIDATE_POOL",
    default=200,
    constant="MAX_RECALL_CANDIDATE_POOL",
    module="app.memory.limits",
)
"""Hybrid-retrieval k₁ — candidate pool size BEFORE composite scoring.

Matches the existing pipeline in ``docs/architecture/memory.md`` §5.2:

    query → hybrid retrieve (BM25 + dense + ColBERT) → top-k₁=200
         → metadata filter → composite score → top-k₂=50
         → cross-encoder rerank → top-k₃=12
         → dedup → top-k₄=8

200 candidates is the operational ceiling for the active recall
window. Tenants with higher recall pressure get this raised via the
per-tenant override surface — but the floor for everyone is 200.
"""


MAX_RECALL_FINAL_K: Final[int] = resolve_int_required(
    "MEMORY_MAX_RECALL_FINAL_K",
    default=12,
    constant="MAX_RECALL_FINAL_K",
    module="app.memory.limits",
)
"""Final result count AFTER rerank + dedup.

Default 12 matches memory.md §5.2 k₃. Callers may request smaller k
(any value from 1 to 12); requests above 12 are truncated AND
audited so dashboards can detect "callers want more than the recall
pipeline can deliver" pressure.
"""


MAX_RECALL_TIME_WINDOW_DAYS: Final[int] = resolve_int_required(
    "MEMORY_MAX_RECALL_TIME_WINDOW_DAYS",
    default=365,
    constant="MAX_RECALL_TIME_WINDOW_DAYS",
    module="app.memory.limits",
)
"""Max temporal span for recall queries. Wider windows are truncated
to this value + audited."""


# ---------------------------------------------------------------------------
# Lineage + reflection depth caps.
# ---------------------------------------------------------------------------


MAX_LINEAGE_DEPTH: Final[int] = resolve_int_required(
    "MEMORY_MAX_LINEAGE_DEPTH",
    default=8,
    constant="MAX_LINEAGE_DEPTH",
    module="app.memory.limits",
)
"""Max depth for ``lineage_walk``. Beyond this, raise
:class:`LineageDepthExceeded` with the partial result attached to
the exception."""


MAX_REFLECTION_CHAIN_DEPTH: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_CHAIN_DEPTH",
    default=4,
    constant="MAX_REFLECTION_CHAIN_DEPTH",
    module="app.memory.limits",
)
"""Max depth for reflection-of-reflection chains. Beyond this, the
reflection scheduler refuses to chain further. Prevents runaway
abstraction towers."""


MAX_REFLECTION_QUESTIONS_PER_CYCLE: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_QUESTIONS_PER_CYCLE",
    default=64,
    constant="MAX_REFLECTION_QUESTIONS_PER_CYCLE",
    module="app.memory.limits",
)
MAX_REFLECTION_SOURCE_ITEM_CHARS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_SOURCE_ITEM_CHARS",
    default=2_000,
    constant="MAX_REFLECTION_SOURCE_ITEM_CHARS",
    module="app.memory.limits",
)
MAX_REFLECTION_SOURCE_ITEMS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_SOURCE_ITEMS",
    default=64,
    constant="MAX_REFLECTION_SOURCE_ITEMS",
    module="app.memory.limits",
)
MAX_REFLECTION_HORIZON_HOURS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_HORIZON_HOURS",
    default=24 * 365,
    constant="MAX_REFLECTION_HORIZON_HOURS",
    module="app.memory.limits",
)
MAX_PUBLIC_REFLECTION_QUESTIONS_PER_GRANT: Final[int] = resolve_int_required(
    "MEMORY_MAX_PUBLIC_REFLECTION_QUESTIONS_PER_GRANT",
    default=64,
    constant="MAX_PUBLIC_REFLECTION_QUESTIONS_PER_GRANT",
    module="app.memory.limits",
)
"""Maximum total provider questions admitted by one public reflection grant.

This is a work authorization boundary, not a Memory-capability ceiling. An
authenticated caller may explicitly renew a completed grant for another
bounded stage without deleting or making older Memory unreachable.
"""

MAX_PUBLIC_REFLECTION_HORIZON_HOURS_PER_GRANT: Final[int] = resolve_int_required(
    "MEMORY_MAX_PUBLIC_REFLECTION_HORIZON_HOURS_PER_GRANT",
    default=24 * 365,
    constant="MAX_PUBLIC_REFLECTION_HORIZON_HOURS_PER_GRANT",
    module="app.memory.limits",
)
"""Maximum additional historical horizon admitted by one public grant."""

MAX_PUBLIC_REFLECTION_STAGES_PER_GRANT: Final[int] = resolve_int_required(
    "MEMORY_MAX_PUBLIC_REFLECTION_STAGES_PER_GRANT",
    default=128,
    constant="MAX_PUBLIC_REFLECTION_STAGES_PER_GRANT",
    module="app.memory.limits",
)
"""Maximum bounded DB/projection stages admitted by one public grant."""
MAX_REFLECTION_QUESTION_RESPONSE_CHARS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_QUESTION_RESPONSE_CHARS",
    default=64_000,
    constant="MAX_REFLECTION_QUESTION_RESPONSE_CHARS",
    module="app.memory.limits",
)
MAX_REFLECTION_QUESTION_CHARS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_QUESTION_CHARS",
    default=1_000,
    constant="MAX_REFLECTION_QUESTION_CHARS",
    module="app.memory.limits",
)
MAX_REFLECTION_INSIGHT_CHARS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_INSIGHT_CHARS",
    default=4_000,
    constant="MAX_REFLECTION_INSIGHT_CHARS",
    module="app.memory.limits",
)
_configured_reflection_prompt_chars = resolve_int_required(
    "MEMORY_MAX_REFLECTION_PROMPT_CHARS",
    default=30_000,
    constant="MAX_REFLECTION_PROMPT_CHARS",
    module="app.memory.limits",
)
MAX_REFLECTION_PROMPT_CHARS: Final[int] = min(
    _configured_reflection_prompt_chars,
    MAX_MESSAGE_CONTENT_LENGTH,
)
"""Effective prompt cap cannot exceed the canonical executor message schema."""

MAX_REFLECTION_PROVIDER_CALL_SECONDS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_PROVIDER_CALL_SECONDS",
    default=30,
    constant="MAX_REFLECTION_PROVIDER_CALL_SECONDS",
    module="app.memory.limits",
)
MAX_REFLECTION_PROVIDER_CYCLE_SECONDS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_PROVIDER_CYCLE_SECONDS",
    default=600,
    constant="MAX_REFLECTION_PROVIDER_CYCLE_SECONDS",
    module="app.memory.limits",
)
MAX_REFLECTION_PROVIDER_CONCURRENCY: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_PROVIDER_CONCURRENCY",
    default=4,
    constant="MAX_REFLECTION_PROVIDER_CONCURRENCY",
    module="app.memory.limits",
)
MAX_REFLECTION_PROVIDER_PENDING_CALLS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_PROVIDER_PENDING_CALLS",
    default=128,
    constant="MAX_REFLECTION_PROVIDER_PENDING_CALLS",
    module="app.memory.limits",
)
MAX_REFLECTION_EMBEDDING_SECONDS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_EMBEDDING_SECONDS",
    default=10,
    constant="MAX_REFLECTION_EMBEDDING_SECONDS",
    module="app.memory.limits",
)
MAX_REFLECTION_EMBEDDING_WORKERS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_EMBEDDING_WORKERS",
    default=2,
    constant="MAX_REFLECTION_EMBEDDING_WORKERS",
    module="app.memory.limits",
)
MAX_REFLECTION_DB_STATEMENT_MS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_DB_STATEMENT_MS",
    default=5_000,
    constant="MAX_REFLECTION_DB_STATEMENT_MS",
    module="app.memory.limits",
)
MAX_REFLECTION_DB_LOCK_MS: Final[int] = resolve_int_required(
    "MEMORY_MAX_REFLECTION_DB_LOCK_MS",
    default=2_000,
    constant="MAX_REFLECTION_DB_LOCK_MS",
    module="app.memory.limits",
)
REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN: Final[int] = resolve_int_required(
    "MEMORY_REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN",
    default=6,
    constant="REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN",
    module="app.memory.limits",
)
"""Technical reflection work/input/output budgets; forty questions remain admitted."""

RECALL_RATE_LIMIT_PER_PRINCIPAL_PER_MIN: Final[int] = resolve_int_required(
    "MEMORY_RECALL_RATE_LIMIT_PER_PRINCIPAL_PER_MIN",
    default=120,
    constant="RECALL_RATE_LIMIT_PER_PRINCIPAL_PER_MIN",
    module="app.memory.limits",
)
"""Per-operation recall budget, not a stored-Memory or recall-horizon cap.

Continuation remains valid after a 429, so a legitimate long-horizon task can
resume its next bounded page without losing or making older Memory unreachable.
"""

MAX_PUBLIC_MEMORY_REQUEST_BYTES: Final[int] = resolve_int_required(
    "MEMORY_MAX_PUBLIC_REQUEST_BYTES",
    default=524_288,
    constant="MAX_PUBLIC_MEMORY_REQUEST_BYTES",
    module="app.memory.limits",
)
"""Maximum wire body for one public Memory operation.

This is enforced while ASGI chunks are received, before JSON parsing or
dependency execution.  It bounds one request only: durable Memory capacity and
later continuation pages are unaffected.
"""

MAX_MEMORY_PROVIDER_CALL_SECONDS: Final[int] = resolve_int_required(
    "MEMORY_MAX_PROVIDER_CALL_SECONDS",
    default=15,
    constant="MAX_MEMORY_PROVIDER_CALL_SECONDS",
    module="app.memory.limits",
)
MAX_MEMORY_PROVIDER_OPERATION_SECONDS: Final[int] = resolve_int_required(
    "MEMORY_MAX_PROVIDER_OPERATION_SECONDS",
    default=45,
    constant="MAX_MEMORY_PROVIDER_OPERATION_SECONDS",
    module="app.memory.limits",
)
MAX_MEMORY_PROVIDER_WORKERS: Final[int] = resolve_int_required(
    "MEMORY_MAX_PROVIDER_WORKERS",
    default=8,
    constant="MAX_MEMORY_PROVIDER_WORKERS",
    module="app.memory.limits",
)
MAX_MEMORY_PROVIDER_PENDING_CALLS: Final[int] = resolve_int_required(
    "MEMORY_MAX_PROVIDER_PENDING_CALLS",
    default=64,
    constant="MAX_MEMORY_PROVIDER_PENDING_CALLS",
    module="app.memory.limits",
)
"""Bound synchronous PII/importance/embedding work without shrinking recall.

Timed-out work retains its slot until the underlying provider exits, preventing
abandoned calls from creating an unbounded thread/queue fan-out.
"""

MAX_MEMORY_OUTBOX_BATCH_SIZE: Final[int] = resolve_int_required(
    "MEMORY_OUTBOX_BATCH_SIZE",
    default=100,
    constant="MAX_MEMORY_OUTBOX_BATCH_SIZE",
    module="app.memory.limits",
)
MAX_MEMORY_OUTBOX_BATCHES_PER_CYCLE: Final[int] = resolve_int_required(
    "MEMORY_OUTBOX_BATCHES_PER_CYCLE",
    default=10,
    constant="MAX_MEMORY_OUTBOX_BATCHES_PER_CYCLE",
    module="app.memory.limits",
)
MAX_MEMORY_OUTBOX_POLL_SECONDS: Final[int] = resolve_int_required(
    "MEMORY_OUTBOX_POLL_SECONDS",
    default=2,
    constant="MAX_MEMORY_OUTBOX_POLL_SECONDS",
    module="app.memory.limits",
)
MAX_MEMORY_OUTBOX_BACKOFF_SECONDS: Final[int] = resolve_int_required(
    "MEMORY_OUTBOX_BACKOFF_SECONDS",
    default=15,
    constant="MAX_MEMORY_OUTBOX_BACKOFF_SECONDS",
    module="app.memory.limits",
)
MAX_MEMORY_OUTBOX_RETRY_EVERY_CYCLES: Final[int] = resolve_int_required(
    "MEMORY_OUTBOX_RETRY_EVERY_CYCLES",
    default=4,
    constant="MAX_MEMORY_OUTBOX_RETRY_EVERY_CYCLES",
    module="app.memory.limits",
)
MAX_MEMORY_OUTBOX_PROVIDER_SECONDS: Final[int] = resolve_int_required(
    "MEMORY_OUTBOX_PROVIDER_SECONDS",
    default=10,
    constant="MAX_MEMORY_OUTBOX_PROVIDER_SECONDS",
    module="app.memory.limits",
)
MAX_MEMORY_OUTBOX_DB_STATEMENT_MS: Final[int] = resolve_int_required(
    "MEMORY_OUTBOX_DB_STATEMENT_MS",
    default=5_000,
    constant="MAX_MEMORY_OUTBOX_DB_STATEMENT_MS",
    module="app.memory.limits",
)
MAX_MEMORY_OUTBOX_DB_LOCK_MS: Final[int] = resolve_int_required(
    "MEMORY_OUTBOX_DB_LOCK_MS",
    default=2_000,
    constant="MAX_MEMORY_OUTBOX_DB_LOCK_MS",
    module="app.memory.limits",
)
"""Bound one outbox cycle without reducing durable Memory or retry horizon.

Rows beyond one cycle remain durable and are continued on the next cycle.
Provider failures leave the exact row pending with visible error evidence.
"""


# ---------------------------------------------------------------------------
# Artifact + write-rate caps.
# ---------------------------------------------------------------------------


MAX_ARTIFACTS_PER_MEMORY: Final[int] = resolve_int_required(
    "MEMORY_MAX_ARTIFACTS_PER_MEMORY",
    default=16,
    constant="MAX_ARTIFACTS_PER_MEMORY",
    module="app.memory.limits",
)
"""Max multimodal artifacts attachable to a single memory row."""


WRITE_RATE_LIMIT_PER_TENANT_PER_MIN: Final[int] = resolve_int_required(
    "MEMORY_WRITE_RATE_LIMIT_PER_TENANT_PER_MIN",
    default=60,
    constant="WRITE_RATE_LIMIT_PER_TENANT_PER_MIN",
    module="app.memory.limits",
)
"""Per-principal public Memory-write rate limit per minute.

The public route consumes this budget before PII, embedding or storage work.
Persistence intent never bypasses the abuse/resource boundary. Internal write
surfaces still need operation-specific budgets before WP-12 closure.
"""


MAX_PUBLIC_REMEMBER_CONTENT_BYTES: Final[int] = resolve_int_required(
    "MEMORY_MAX_PUBLIC_REMEMBER_CONTENT_BYTES",
    default=16_384,
    constant="MAX_PUBLIC_REMEMBER_CONTENT_BYTES",
    module="app.memory.limits",
)
"""Maximum UTF-8 payload admitted as public Memory content.

The public route checks bytes, rather than Python character count, before PII,
importance and embedding providers receive the value. Operators may tune the
bound explicitly; it is a resource-safety limit, not an intelligence or
retention policy.
"""

MAX_PUBLIC_REMEMBER_TAGS: Final[int] = resolve_int_required(
    "MEMORY_MAX_PUBLIC_REMEMBER_TAGS",
    default=32,
    constant="MAX_PUBLIC_REMEMBER_TAGS",
    module="app.memory.limits",
)
MAX_PUBLIC_REMEMBER_ENTITIES: Final[int] = resolve_int_required(
    "MEMORY_MAX_PUBLIC_REMEMBER_ENTITIES",
    default=64,
    constant="MAX_PUBLIC_REMEMBER_ENTITIES",
    module="app.memory.limits",
)
MAX_PUBLIC_REMEMBER_LABEL_BYTES: Final[int] = resolve_int_required(
    "MEMORY_MAX_PUBLIC_REMEMBER_LABEL_BYTES",
    default=256,
    constant="MAX_PUBLIC_REMEMBER_LABEL_BYTES",
    module="app.memory.limits",
)
"""Public label count and UTF-8 item-size budgets for tags/entities."""


# ---------------------------------------------------------------------------
# Selective-memory discipline (operator Q2 — configurable + observable).
# ---------------------------------------------------------------------------


IMPORTANCE_WRITE_THRESHOLD: Final[float] = resolve_float_required(
    "MEMORY_IMPORTANCE_WRITE_THRESHOLD",
    default=2.0,
    constant="IMPORTANCE_WRITE_THRESHOLD",
    module="app.memory.limits",
)
"""Legacy importance boundary retained for ranking telemetry (0-10 scale).

Importance is not lifecycle or persistence authority. Authorized durable
writes below this value are still stored and remain recallable; the value may
be used to classify/rank them and to interpret historical drop audits from
versions that incorrectly treated a model score as consent to discard Memory.

The following row classes remain continuity-critical ranking signals:

* Memory rows of cognitive category ``preference``
* Memory rows of engineering kind ``architectural_decision``
* Memory rows of engineering kind ``constraint_history``
* Memory rows of engineering kind ``human_preference``
* User-asserted facts (``EventSource.USER_ASSERTION``)
* Critical operational events (``OperationalMemoryPayload.severity in {error, critical}``)
"""


# ---------------------------------------------------------------------------
# Emotional-contextual TTL hard cap (operator-locked §14.3).
# ---------------------------------------------------------------------------


EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS: Final[int] = resolve_int_required(
    "MEMORY_EMOTIONAL_TTL_HARD_CAP_HOURS",
    default=168,
    constant="EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS",
    module="app.memory.limits",
)
"""Hard cap on ``EmotionalContextualMemoryShape.ttl_at``. Writes
exceeding this raise :class:`EmotionalContextualTTLExceeded`. Tied
to the operator-locked governance discipline preventing personality
modeling / long-term mood profiling."""


EMOTIONAL_CONTEXTUAL_DEFAULT_TTL_HOURS: Final[int] = resolve_int_required(
    "MEMORY_EMOTIONAL_DEFAULT_TTL_HOURS",
    default=48,
    constant="EMOTIONAL_CONTEXTUAL_DEFAULT_TTL_HOURS",
    module="app.memory.limits",
)
"""Default TTL when ``ttl_at`` is not explicitly set. Aggressive by
design — short-lived per §14.3."""


# ---------------------------------------------------------------------------
# Continuity-quality + high-signal preservation defaults.
# ---------------------------------------------------------------------------


PREFERENCE_DECAY_FLOOR_DEFAULT: Final[float] = resolve_float_required(
    "MEMORY_PREFERENCE_DECAY_FLOOR",
    default=0.5,
    constant="PREFERENCE_DECAY_FLOOR_DEFAULT",
    module="app.memory.limits",
)
"""Preferences resist decay aggressively. Composite score for a
preference memory cannot fall below this floor regardless of recency
or access count."""


ARCHITECTURAL_DECISION_FORCE_PERSIST_DEFAULT: Final[bool] = True
"""Memory rows of engineering kind ``architectural_decision`` default
to ``force_persist=True``. Architectural decisions are continuity-
critical signals per the operator caution — they must remain reliably
recoverable."""


PROJECT_CONTEXT_DECAY_FLOOR_DEFAULT: Final[float] = resolve_float_required(
    "MEMORY_PROJECT_CONTEXT_DECAY_FLOOR",
    default=0.3,
    constant="PROJECT_CONTEXT_DECAY_FLOOR_DEFAULT",
    module="app.memory.limits",
)
"""Project-scoped memory rows resist decay. Lower than preferences
because projects complete + go stale; but high enough that in-flight
project context survives short interaction droughts."""


# ---------------------------------------------------------------------------
# Exceptions — typed hierarchy inheriting from one base.
# ---------------------------------------------------------------------------


class MemoryLimitExceeded(Exception):
    """Base for every memory-substrate limit-exceeded exception.

    Carries ``error_code`` (snake_case, stable) and ``http_status``
    attributes for RFC 7807 mapping in the cognitive-error chain.
    """

    error_code: str = "memory_limit_exceeded"
    http_status: int | None = 413


class ActiveMemoryCountExceeded(MemoryLimitExceeded):
    """Tenant has reached ``MAX_ACTIVE_MEMORIES_PER_TENANT``."""

    error_code: str = "memory_active_count_exceeded"
    http_status: int | None = 413

    def __init__(self, tenant_id: str, current_count: int) -> None:
        super().__init__(
            f"tenant {tenant_id!r} has {current_count} active memories; "
            f"cap is {MAX_ACTIVE_MEMORIES_PER_TENANT}"
        )
        self.tenant_id = tenant_id
        self.current_count = current_count


class LineageDepthExceeded(MemoryLimitExceeded):
    """``lineage_walk`` would exceed ``MAX_LINEAGE_DEPTH``.

    Carries ``.partial`` — the lineage trail collected before the
    depth bound was hit, so the caller can surface a truncated answer
    rather than losing the work."""

    error_code: str = "memory_lineage_depth_exceeded"
    http_status: int | None = 413

    def __init__(
        self,
        max_depth: int,
        partial: object = None,
        continuation: object = None,
    ) -> None:
        super().__init__(f"lineage_walk would exceed max_depth={max_depth}")
        self.max_depth = max_depth
        self.partial = partial
        self.continuation = continuation


class ReflectionChainDepthExceeded(MemoryLimitExceeded):
    """Reflection-of-reflection chain would exceed
    ``MAX_REFLECTION_CHAIN_DEPTH``."""

    error_code: str = "memory_reflection_chain_depth_exceeded"
    http_status: int | None = 413


class ReflectionQuestionBudgetExceeded(MemoryLimitExceeded):
    """A reflection cycle requested more model work than the technical cap."""

    error_code: str = "memory_reflection_question_budget_exceeded"
    http_status: int | None = 422


class ReflectionHorizonExceeded(MemoryLimitExceeded):
    """A reflection cycle requested a lookback beyond the technical cap."""

    error_code: str = "memory_reflection_horizon_exceeded"
    http_status: int | None = 422


class ArtifactCountExceeded(MemoryLimitExceeded):
    """Attempted to attach more than ``MAX_ARTIFACTS_PER_MEMORY``
    artifacts to a single memory row.

    Phase 6.1.5: carries ``memory_id`` + ``current_count`` so callers
    can surface actionable error UX matching the
    :class:`ActiveMemoryCountExceeded` pattern (operator invariant
    #4 observability).
    """

    error_code: str = "memory_artifact_count_exceeded"
    http_status: int | None = 413

    def __init__(self, memory_id: str, current_count: int) -> None:
        super().__init__(
            f"memory {memory_id!r} has {current_count} artifacts; "
            f"cap is {MAX_ARTIFACTS_PER_MEMORY}"
        )
        self.memory_id = memory_id
        self.current_count = current_count


class RecallKExceeded(MemoryLimitExceeded):
    """Caller requested ``k > MAX_RECALL_FINAL_K``. The recall
    pipeline truncates AND emits an audit row so dashboards can
    measure the pressure."""

    error_code: str = "memory_recall_k_exceeded"
    http_status: int | None = 413


class RecallTimeWindowExceeded(MemoryLimitExceeded):
    """Caller requested a temporal window wider than
    ``MAX_RECALL_TIME_WINDOW_DAYS``. Truncated + audited."""

    error_code: str = "memory_recall_time_window_exceeded"
    http_status: int | None = 413


class WriteRateLimitExceeded(MemoryLimitExceeded):
    """A principal exceeded ``WRITE_RATE_LIMIT_PER_TENANT_PER_MIN``.

    Public writes are refused before expensive or durable effects. A trusted
    persistence classification cannot widen the resource budget.
    """

    error_code: str = "memory_write_rate_limit_exceeded"
    http_status: int | None = 429


class EmotionalContextualTTLExceeded(MemoryLimitExceeded):
    """``EmotionalContextualMemoryShape.ttl_at`` exceeds the 7-day
    hard cap. Operator-locked governance discipline prevents long-
    term mood profiling."""

    error_code: str = "memory_emotional_contextual_ttl_exceeded"
    http_status: int | None = 422


__all__ = [
    "ARCHITECTURAL_DECISION_FORCE_PERSIST_DEFAULT",
    "ActiveMemoryCountExceeded",
    "ArtifactCountExceeded",
    "EMOTIONAL_CONTEXTUAL_DEFAULT_TTL_HOURS",
    "EMOTIONAL_CONTEXTUAL_TTL_HARD_CAP_HOURS",
    "EmotionalContextualTTLExceeded",
    "IMPORTANCE_WRITE_THRESHOLD",
    "LineageDepthExceeded",
    "MAX_ACTIVE_MEMORIES_PER_TENANT",
    "MAX_ARTIFACTS_PER_MEMORY",
    "MAX_LINEAGE_DEPTH",
    "MAX_PUBLIC_REFLECTION_HORIZON_HOURS_PER_GRANT",
    "MAX_PUBLIC_REFLECTION_QUESTIONS_PER_GRANT",
    "MAX_PUBLIC_REFLECTION_STAGES_PER_GRANT",
    "MAX_PUBLIC_REMEMBER_CONTENT_BYTES",
    "MAX_PUBLIC_REMEMBER_ENTITIES",
    "MAX_PUBLIC_REMEMBER_LABEL_BYTES",
    "MAX_PUBLIC_REMEMBER_TAGS",
    "MAX_RECALL_CANDIDATE_POOL",
    "MAX_RECALL_FINAL_K",
    "MAX_RECALL_TIME_WINDOW_DAYS",
    "MAX_REFLECTION_CHAIN_DEPTH",
    "MAX_REFLECTION_INSIGHT_CHARS",
    "MAX_REFLECTION_HORIZON_HOURS",
    "MAX_REFLECTION_DB_LOCK_MS",
    "MAX_REFLECTION_DB_STATEMENT_MS",
    "MAX_REFLECTION_EMBEDDING_SECONDS",
    "MAX_REFLECTION_EMBEDDING_WORKERS",
    "MAX_REFLECTION_QUESTIONS_PER_CYCLE",
    "MAX_REFLECTION_QUESTION_CHARS",
    "MAX_REFLECTION_QUESTION_RESPONSE_CHARS",
    "MAX_REFLECTION_PROMPT_CHARS",
    "MAX_REFLECTION_PROVIDER_CALL_SECONDS",
    "MAX_REFLECTION_PROVIDER_CONCURRENCY",
    "MAX_REFLECTION_PROVIDER_CYCLE_SECONDS",
    "MAX_REFLECTION_PROVIDER_PENDING_CALLS",
    "MAX_REFLECTION_SOURCE_ITEM_CHARS",
    "MAX_REFLECTION_SOURCE_ITEMS",
    "MemoryLimitExceeded",
    "PREFERENCE_DECAY_FLOOR_DEFAULT",
    "PROJECT_CONTEXT_DECAY_FLOOR_DEFAULT",
    "RecallKExceeded",
    "RecallTimeWindowExceeded",
    "RECALL_RATE_LIMIT_PER_PRINCIPAL_PER_MIN",
    "REFLECTION_RATE_LIMIT_PER_PRINCIPAL_PER_MIN",
    "ReflectionChainDepthExceeded",
    "ReflectionHorizonExceeded",
    "ReflectionQuestionBudgetExceeded",
    "WRITE_RATE_LIMIT_PER_TENANT_PER_MIN",
    "WriteRateLimitExceeded",
]
