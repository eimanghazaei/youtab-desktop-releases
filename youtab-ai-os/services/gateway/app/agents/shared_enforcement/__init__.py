"""Shared, durable enforcement counters for multi-worker execution (ADR-0046).

Rate limiting and voice spend caps were process-local: a module-level dict
(`app.security.rate_limit.requests_store`) and a `threading.Lock`-guarded set of
counters (`app.voice.verification.cost_guard`). Each lives "as long as the
process", so running the gateway with ``--workers N`` gives N independent copies
of every counter and multiplies the ceiling by N. Two workers permit twice the
request rate and — because the SMS caps are money — twice the daily spend.

ADR-0046 requires that "a limit means the same thing regardless of how many
workers run". This package holds the shared-durable primitive those controls are
rewired onto: a single counter row per ``(scope, resource_key, window_key)`` in
PostgreSQL, mutated with an atomic conditional increment
(``INSERT … ON CONFLICT … DO UPDATE … WHERE … RETURNING``). The database, not the
process, is the one place the count lives, so N workers enforce one ceiling.

Three admission shapes are exposed, and the difference between the last two is
the ADR's fail-visible contract:

* :func:`~app.agents.shared_enforcement.counters.try_consume` — a windowed or
  daily ceiling (the rate limit, the spend cap). Exceeding it is a real breach:
  the outcome is ``LIMIT_EXCEEDED`` and the caller refuses (visibly), never
  fabricates success.
* :func:`~app.agents.shared_enforcement.counters.try_acquire_slot` /
  :func:`~app.agents.shared_enforcement.counters.release_slot` — a shared
  concurrency bound. Being at capacity is temporary, so the outcome is
  ``AT_CAPACITY``: the caller signals *retryable backpressure* that the
  durable-execution substrate (PR #352) re-enqueues and resumes once a slot
  frees. It is not a refusal (no 503) and not a fabricated grant.

Do NOT raise the Uvicorn worker count until callers read these shared counters;
that is a later, separately authorized change. This package is the prerequisite
that makes it safe.
"""

from __future__ import annotations

from .counters import (
    ConsumeResult,
    Outcome,
    current_value,
    release_slot,
    shared_enforcement_backend,
    sweep_expired,
    try_acquire_slot,
    try_consume,
    uses_shared_backend,
)
from .db_models import SharedEnforcementCounter

__all__ = [
    "ConsumeResult",
    "Outcome",
    "SharedEnforcementCounter",
    "current_value",
    "release_slot",
    "shared_enforcement_backend",
    "sweep_expired",
    "try_acquire_slot",
    "try_consume",
    "uses_shared_backend",
]
