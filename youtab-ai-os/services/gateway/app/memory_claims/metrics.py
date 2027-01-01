"""Low-cardinality, non-PII telemetry for the claim runtime (ADR-0068 §5.10).

Every label domain is bounded by a server-side fact — an enum value or a fixed
reason string — never by memory content, a tenant/user id, or model text. All
recording is best-effort: a telemetry error must never turn a real operation into
a failure.
"""

from __future__ import annotations

import logging

from prometheus_client import Counter, Histogram

logger = logging.getLogger(__name__)

_GATE_SECONDS = Histogram(
    "youtab_memory_claims_gate_seconds",
    "Deterministic eligibility-gate latency (no model work).",
    buckets=(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1),
)
_ELIGIBILITY_TOTAL = Counter(
    "youtab_memory_claims_eligibility_total",
    "Eligibility decisions by bounded reason.",
    ["decision"],  # eligible | <ineligible reason> | backpressure
)
_JOBS_TOTAL = Counter(
    "youtab_memory_claims_jobs_total",
    "Extraction jobs reaching a terminal state, by state.",
    ["state"],  # completed | terminal_failed | retryable_failed
)
_EXTRACTION_SECONDS = Histogram(
    "youtab_memory_claims_extraction_seconds",
    "Wall-clock of one extraction+finalization pass.",
    buckets=(0.05, 0.1, 0.5, 1, 2, 5, 10, 30, 60),
)
_ASSERTIONS_TOTAL = Counter(
    "youtab_memory_claims_assertions_total",
    "Assertion authority outcomes, by bounded action.",
    ["outcome"],  # activate | reject | hold | supersede
)
_QUEUE_LAG_SECONDS = Histogram(
    "youtab_memory_claims_queue_lag_seconds",
    "Time from job enqueue to claim.",
    buckets=(0.1, 1, 5, 30, 60, 300, 1800, 7200),
)
_STATE_MISMATCH_TOTAL = Counter(
    "youtab_memory_claims_effective_state_mismatch_total",
    "Assertions whose materialized state disagreed with the derived rule.",
)


def observe_gate_seconds(seconds: float) -> None:
    try:
        _GATE_SECONDS.observe(max(0.0, seconds))
    except Exception:  # noqa: BLE001
        logger.debug("metrics: gate observe failed", exc_info=True)


def count_eligibility(decision: str) -> None:
    try:
        _ELIGIBILITY_TOTAL.labels(decision=decision).inc()
    except Exception:  # noqa: BLE001
        logger.debug("metrics: eligibility count failed", exc_info=True)


def count_job(state: str) -> None:
    try:
        _JOBS_TOTAL.labels(state=state).inc()
    except Exception:  # noqa: BLE001
        logger.debug("metrics: job count failed", exc_info=True)


def observe_extraction_seconds(seconds: float) -> None:
    try:
        _EXTRACTION_SECONDS.observe(max(0.0, seconds))
    except Exception:  # noqa: BLE001
        logger.debug("metrics: extraction observe failed", exc_info=True)


def count_assertion(outcome: str) -> None:
    try:
        _ASSERTIONS_TOTAL.labels(outcome=outcome).inc()
    except Exception:  # noqa: BLE001
        logger.debug("metrics: assertion count failed", exc_info=True)


def observe_queue_lag_seconds(seconds: float) -> None:
    try:
        _QUEUE_LAG_SECONDS.observe(max(0.0, seconds))
    except Exception:  # noqa: BLE001
        logger.debug("metrics: queue lag observe failed", exc_info=True)


def count_state_mismatch(n: int = 1) -> None:
    try:
        _STATE_MISMATCH_TOTAL.inc(n)
    except Exception:  # noqa: BLE001
        logger.debug("metrics: mismatch count failed", exc_info=True)
