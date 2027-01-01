"""Queue-depth telemetry for background schedulers (SCALE-03, BN-05).

This module is deliberately separate from :mod:`app.monitoring.metrics` (the
HTTP/LLM demand-side metrics owned by SCALE-01): the two lanes evolve
independently, and putting the scheduler's queue gauges here keeps SCALE-03 from
editing a file another lane owns.

Label discipline mirrors ``metrics.py`` exactly — the ONLY label is
``queue_name``, and it is a bounded, code-defined constant (see
:data:`AGENT_CALL_QUEUE`), never anything derived from a task row, a tenant, a
user, or any request input. So every series here is low-cardinality and PII-free,
the same hard invariant the ``/metrics`` endpoint relies on.

Two signals:

* :data:`QUEUE_DEPTH` — a gauge SET to the number of reconcilable/dispatchable
  rows the scheduler observed in its most recent scan. It is the backlog size,
  which is exactly what a bounded batch (BN-05) makes it possible to fall
  behind on, so it must be observable.
* :data:`QUEUE_SERVICE_SECONDS` — a histogram of how long it takes to *service*
  one queued item (place the outbound call). This is the per-item work the
  scheduler now offloads off the event loop; timing it is how a saturated
  dispatch path becomes visible instead of silently starving the loop.

Recording is best-effort by construction: a telemetry failure must never abort a
scheduler cycle or convert a dispatch into a crash.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

from prometheus_client import Gauge, Histogram

logger = logging.getLogger(__name__)

#: The only queue this module observes today. A bounded, code-defined constant
#: so ``queue_name`` can never become a high-cardinality label.
AGENT_CALL_QUEUE = "agent_call"

# Service-time buckets span a fast provider ack (~10ms) through a slow outbound
# dispatch (tens of seconds), so the histogram is meaningful across that range.
_SERVICE_BUCKETS = (
    0.01,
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

QUEUE_DEPTH = Gauge(
    "youtab_queue_depth",
    "Number of items observed in a scheduler queue's most recent scan (backlog size)",
    ["queue_name"],
)

QUEUE_SERVICE_SECONDS = Histogram(
    "youtab_queue_service_seconds",
    "Time to service (dispatch) one queued item",
    ["queue_name"],
    buckets=_SERVICE_BUCKETS,
)


def set_queue_depth(queue_name: str, depth: int) -> None:
    """Set the observed backlog depth for ``queue_name``. Best-effort."""
    try:
        QUEUE_DEPTH.labels(queue_name=queue_name).set(depth)
    except Exception:
        # Telemetry is best-effort: never propagate into the scheduler loop.
        logger.debug("queue-depth metric recording failed", exc_info=True)


def observe_queue_service_seconds(queue_name: str, seconds: float) -> None:
    """Record one item's service duration for ``queue_name``. Best-effort."""
    try:
        QUEUE_SERVICE_SECONDS.labels(queue_name=queue_name).observe(seconds)
    except Exception:
        logger.debug("queue-service metric recording failed", exc_info=True)


@contextmanager
def queue_service_timer(queue_name: str) -> Iterator[None]:
    """Time the enclosed work and record it as one service observation.

    The duration is recorded in a ``finally`` so a dispatch that raises is still
    timed — a queue whose items keep failing slowly is exactly what needs to be
    visible. Wrapping an ``await`` inside this sync context manager is fine: the
    awaited call runs inside the ``with`` block of the async caller.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        observe_queue_service_seconds(queue_name, time.perf_counter() - start)


__all__ = [
    "AGENT_CALL_QUEUE",
    "QUEUE_DEPTH",
    "QUEUE_SERVICE_SECONDS",
    "observe_queue_service_seconds",
    "queue_service_timer",
    "set_queue_depth",
]
