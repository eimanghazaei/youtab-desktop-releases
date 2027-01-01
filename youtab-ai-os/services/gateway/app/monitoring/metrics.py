"""Low-cardinality Prometheus metrics for the gateway (SCALE-01, BN-08).

Every label domain here is BOUNDED by server-side facts, never by client input:

* ``route_template`` is the matched FastAPI route path (e.g. ``/v1/chat`` or
  ``/v1/youtab_chat/threads/{thread_id}/messages``) — one of ~200 code-defined
  templates — and collapses to a single ``__unmatched__`` constant when no route
  matched. It is NEVER ``request.url.path`` (raw), which is unbounded on
  id-bearing routes and was the BN-08 cardinality/DoS defect.
* ``method`` is normalised to the standard verb set (unknown verbs → ``OTHER``).
* ``status_class`` is the response's own status bucket (``2xx`` … ``5xx``).
* ``provider`` / ``model`` / ``engine`` come from the resolved Engine Registry
  identity, never from a request body (there is no user-supplied model field).

No label carries a raw path, ``user_id``, ``tenant_id``, request/session id,
prompt/response text, or a secret — the ``/metrics`` endpoint is unauthenticated
at the app layer by default (host nginx denies it), so "every label is PII-free"
is a hard invariant enforced by tests.

Recording helpers are best-effort by construction: a telemetry error must never
convert a real response into a 500, nor abort inference. Multiprocess/replica
aggregation is deliberately out of scope here — production runs a single uvicorn
worker, so the process-local registry is a complete view; cross-process totals
are a SCALE-06 (multi-replica) scrape-layer concern.
"""

import logging

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

logger = logging.getLogger(__name__)

# Sentinel used whenever no route matched (404 / fuzzing). A single constant
# keeps an unauthenticated path-spray attacker from minting one series per URL.
UNMATCHED_ROUTE = "__unmatched__"

# Standard HTTP verbs; any other token a raw client sends collapses to OTHER so
# ``method`` stays strictly bounded.
_ALLOWED_METHODS = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE", "CONNECT"}
)

# Latency buckets span control-plane routes (~5ms) through long streamed chat
# responses (30-60s), so the histogram is meaningful for both regimes.
_HTTP_LATENCY_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    float("inf"),
)
# Time-to-first-token: sub-100ms to ~30s.
_TTFT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, float("inf"))

REQUEST_COUNT = Counter(
    "youtab_http_requests_total",
    "Total HTTP requests",
    ["method", "route_template", "status_class"],
)

REQUEST_LATENCY = Histogram(
    "youtab_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "route_template"],
    buckets=_HTTP_LATENCY_BUCKETS,
)

# Demand-side inference observability (SCALE-01 half of SCALE-01/SCALE-07). These
# feed the capacity model's currently-unmeasured TPS / provider-latency inputs.
LLM_TTFT_SECONDS = Histogram(
    "youtab_llm_ttft_seconds",
    "LLM time to first content token (measured streaming turns only)",
    ["provider", "model", "engine"],
    buckets=_TTFT_BUCKETS,
)

# Monotonic completion-token counter. Throughput (tokens/sec) is NOT a metric of
# its own: it is derived at query time from this counter's rate, e.g.
#   sum by (provider, model, engine) (rate(youtab_llm_tokens_total[5m]))
# A counter rate is well defined for every turn — including a single-frame
# completion whose whole payload arrives at one instant — so no turn is dropped
# and no zero-window rate is ever fabricated. A per-turn tokens/second histogram
# was deliberately removed (SCALE-01 Option B): a single arrival instant has no
# measurable generation window, and inventing one from time-to-first-token would
# be a queue-inflated falsehood.
LLM_TOKENS_TOTAL = Counter(
    "youtab_llm_tokens_total",
    "LLM generated (completion) tokens, provider-reported only",
    ["provider", "model", "engine"],
)


def normalize_method(method: str) -> str:
    """Bound the ``method`` label to the standard verb set."""
    return method if method in _ALLOWED_METHODS else "OTHER"


def status_class(status_code) -> str:
    """Bucket a numeric status code to its class (``2xx`` … ``5xx``)."""
    try:
        return f"{int(status_code) // 100}xx"
    except (TypeError, ValueError):
        return "unknown"


def record_http_request(method: str, route_template, status_code, duration_seconds: float) -> None:
    """Record one HTTP request. Best-effort: never raises into the request path."""
    try:
        bounded_method = normalize_method(method)
        template = route_template or UNMATCHED_ROUTE
        REQUEST_COUNT.labels(
            method=bounded_method,
            route_template=template,
            status_class=status_class(status_code),
        ).inc()
        REQUEST_LATENCY.labels(
            method=bounded_method,
            route_template=template,
        ).observe(duration_seconds)
    except Exception:
        # Telemetry is best-effort: never propagate into the request/inference
        # path. Debug-log for local diagnosis without adding production noise.
        logger.debug("metric recording failed", exc_info=True)


def record_llm_turn(
    *,
    provider,
    model,
    engine,
    reported: bool,
    ttft_seconds: float | None,
    completion_tokens: int | None,
) -> None:
    """Record one completed streamed inference turn's measured signals.

    Emits two things, both keyed by the Registry-resolved ``{provider, model,
    engine}`` identity: time-to-first-token (a histogram) and the completion-token
    count (a monotonic counter). Throughput (tokens/sec) is intentionally NOT a
    metric here — it is derived at query time as ``rate(youtab_llm_tokens_total)``,
    which is well defined for single-frame and multi-frame turns alike and never
    fabricates a rate for a zero-duration completion.

    ``reported`` is the honesty bit from :class:`UsageSnapshot`. When the provider
    did NOT report real token counts, nothing is emitted — an estimate must never
    be published as a measured value. Best-effort: never raises into the inference
    path. Call this only for turns that actually completed; cancellation and error
    paths must not call it, so a partial/aborted turn is never counted as
    throughput.
    """
    if not reported:
        return
    try:
        labels = {
            "provider": provider or "unknown",
            "model": model or "unknown",
            "engine": engine or "unknown",
        }
        if ttft_seconds is not None and ttft_seconds >= 0:
            LLM_TTFT_SECONDS.labels(**labels).observe(ttft_seconds)
        if completion_tokens and completion_tokens > 0:
            # The counter increments for EVERY measured turn — including a
            # single-frame completion whose whole payload arrives in one content
            # frame — so throughput via rate(youtab_llm_tokens_total) never drops a
            # turn and never divides by a zero window.
            LLM_TOKENS_TOTAL.labels(**labels).inc(completion_tokens)
    except Exception:
        # Telemetry is best-effort: never propagate into the request/inference
        # path. Debug-log for local diagnosis without adding production noise.
        logger.debug("metric recording failed", exc_info=True)


def metrics_response():
    return generate_latest(), CONTENT_TYPE_LATEST
