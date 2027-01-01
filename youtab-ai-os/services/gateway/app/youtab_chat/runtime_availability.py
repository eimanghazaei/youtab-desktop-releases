"""Runtime availability — may a local engine serve production traffic?

Two independent questions, both of which must answer yes:

1. **Administrative eligibility.** Has the Owner enabled local-runtime engines
   for production routing at all? Controlled by
   ``LOCAL_RUNTIME_PRODUCTION_ENABLED``, fail-closed.
2. **Runtime health.** Is the configured runtime actually answering?

The second was added first, and shipping it alone proved insufficient. With
``OLLAMA_BASE_URL`` pointing at a reachable tailnet host, the probe correctly
reported healthy and Automatic routing put a trivial "Hi" back on the local
engine — roughly thirteen seconds for a greeting:

    capability_routing selected_tier=Eco v.01 engine_provider=ollama
    model=qwen3.5:9b ... capability_match=True fallback_used=false

Health is a fact about the world; eligibility is a decision by the Owner.
Conflating them means the moment a machine comes back online it silently
re-enters production, which is exactly what happened. So local eligibility is
now the conjunction:

    administratively_enabled AND runtime_healthy

Turning the runtime on is no longer enough — re-enabling also requires an
explicit configuration change the Owner controls.

Why this exists — the earlier production failure it also prevents:

``DefaultModelSelector`` returns the first row of the capability matrix, and
``ollama.qwen3_5_9b`` carries ``capability_matrix_order = 0``. The chat
endpoint builds its :class:`RoutingContext` with ``provider_health=()``,
which the selector reads as "every provider is healthy"
(``cognitive/model_router/protocols.py``). So every turn that the governance
layer did not claim was dispatched to the local Ollama runtime — whether or
not anything was listening on the configured endpoint. In production
``OLLAMA_BASE_URL`` resolves *inside the gateway container*, where no Ollama
daemon runs, so those turns died on a transport error while the engine looked
perfectly healthy at every layer that reported on it.

The lesson, stated once so the rest of the codebase can rely on it:

* **registration** is not reachability,
* **admission** is not reachability,
* only asking the runtime is reachability.

This module answers that third question and nothing else. It holds no engine
facts, performs no selection and mutates no governance record — deliberately
NOT a second registry or a second router. It returns one boolean that the
existing :mod:`app.youtab_chat.capability_routing` seam consults.

Design constraints, all owner-locked (2026-07-27):

* **Fail closed, twice.** An unset, empty or unrecognised administrative flag
  means ineligible; unknown, unconfigured or unreachable health means
  ineligible. Neither defaults to optimism.
* **No hardcoded topology or identity.** The endpoint comes from the existing
  ``OLLAMA_BASE_URL`` environment variable and nowhere else. This module never
  invents a host, port, IP or tailnet address, and an unset variable is treated
  as "unknown" rather than silently defaulting to localhost. The control is
  named for the *deployment class* (local runtime), not for a provider, model
  or machine, so it keeps working unchanged if the local engine is ever
  something other than Ollama.
* **Bounded.** Sub-second connect/read budget, and a short-lived cache so a
  down runtime costs one probe per :data:`_CACHE_TTL_S` window rather than one
  probe per chat request.

OWASP A09: the probe logs an outcome token and a boolean only. The configured
URL is never logged — it can carry a private tailnet address or an internal
hostname, and this module's log lines reach ops surfaces.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Final

import httpx

log = logging.getLogger(__name__)

_BASE_URL_ENV: Final[str] = "OLLAMA_BASE_URL"
"""Existing variable, reused. Introducing a second one would let the executor
and the health probe disagree about which runtime they are talking about."""

_ADMIN_ENABLED_ENV: Final[str] = "LOCAL_RUNTIME_PRODUCTION_ENABLED"
"""Owner-controlled production eligibility for local-runtime engines.

Named for the deployment class rather than for Ollama, Qwen or any host, so
routing policy carries no provider or machine identity. Read fresh on every
call and never cached: flipping it is an Owner action that must take effect
without a redeploy, and it costs one dict lookup.
"""

_TRUTHY: Final[frozenset[str]] = frozenset({"true", "1", "yes", "on"})
"""Everything else — including unset, empty and typos — is false.

An allowlist rather than a denylist on purpose: a misspelled ``ture`` must
leave production on the safe side of the decision, not the permissive one.
"""

# Sub-second budget. This runs on the request path (off the event loop, via
# asyncio.to_thread at the caller), so it must never be the reason a chat turn
# feels slow. A runtime that cannot complete a TCP handshake in half a second
# is not a runtime we want serving an interactive conversation.
_CONNECT_TIMEOUT_S: Final[float] = 0.5
_READ_TIMEOUT_S: Final[float] = 1.0

# One probe per window, not one per request. Long enough that a hard-down
# runtime costs almost nothing; short enough that bringing Ollama back up is
# reflected within a normal user's retry, without a redeploy.
_CACHE_TTL_S: Final[float] = 30.0

_READINESS_PATH: Final[str] = "/api/tags"
"""Ollama's model listing. Chosen over a bare root GET because it proves the
daemon is not merely accepting sockets but can answer about its own models —
the readiness property that matters before routing a turn to it."""

_lock = threading.Lock()
_cached: tuple[float, bool] | None = None

# ---------------------------------------------------------------------------
# Saturation — the third question, added 2026-08-06 on Owner instruction.
#
# "Available" was the conjunction of two facts: may it serve, and is it
# answering. Neither notices that it is already answering somebody else. The
# local engine is one box running one model; a second concurrent turn does not
# run twice as fast, it queues, and the user waits behind work they cannot see.
#
# So a turn that arrives while the local engine is busy is treated exactly like
# one that arrives while it is down: it falls to the next rung of the ladder,
# Amour. That is a routing decision, not an outage — Eco is still healthy, still
# enabled, and still takes the next turn once the current one finishes.
# ---------------------------------------------------------------------------
_inflight_lock = threading.Lock()
_inflight_local: int = 0

_MAX_CONCURRENT_LOCAL_ENV: Final[str] = "LOCAL_RUNTIME_MAX_CONCURRENCY"
_DEFAULT_MAX_CONCURRENT_LOCAL: Final[int] = 1
"""One turn at a time by default.

A single-GPU Ollama host serialises generation internally, so the second
concurrent request is not slower — it is *waiting*, and the wait is invisible
to every layer that only asks whether the socket answers. Raise it via the env
var on hardware that genuinely runs more than one stream at a time.
"""


def local_runtime_max_concurrency() -> int:
    """How many turns the local engine may serve at once. Fail-safe on garbage."""
    raw = os.environ.get(_MAX_CONCURRENT_LOCAL_ENV, "")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_MAX_CONCURRENT_LOCAL
    return value if value >= 1 else _DEFAULT_MAX_CONCURRENT_LOCAL


def local_runtime_saturated() -> bool:
    """True when every local slot is already occupied by a turn in flight."""
    with _inflight_lock:
        return _inflight_local >= local_runtime_max_concurrency()


def enter_local_turn() -> None:
    """Claim a local slot. Pair with :func:`leave_local_turn` in a finally."""
    global _inflight_local
    with _inflight_lock:
        _inflight_local += 1


def try_enter_local_turn() -> bool:
    """Atomically claim one local slot, or return ``False`` when saturated.

    A separate ``local_runtime_saturated`` then ``enter_local_turn`` pair has a
    check/claim race across threads. EP0 must decide before response headers,
    so it uses this indivisible operation and hands the claim to its stream for
    exactly-once release.
    """

    global _inflight_local
    with _inflight_lock:
        if _inflight_local >= local_runtime_max_concurrency():
            return False
        _inflight_local += 1
        return True


def leave_local_turn() -> None:
    """Release a local slot. Clamped at zero so an unbalanced call cannot
    push the counter negative and make the engine look permanently free."""
    global _inflight_local
    with _inflight_lock:
        _inflight_local = max(0, _inflight_local - 1)


def reset_local_inflight() -> None:
    """Drop the in-flight count. Test seam; also safe in production."""
    global _inflight_local
    with _inflight_lock:
        _inflight_local = 0


def reset_availability_cache() -> None:
    """Drop the cached verdict. Test seam; also safe in production."""
    global _cached
    with _lock:
        _cached = None


def _readiness_url(base_url: str) -> str:
    """Build the readiness URL from a base that may or may not end in ``/v1``.

    ``OLLAMA_BASE_URL`` is consumed by an OpenAI-compatible executor, so
    operators legitimately set it with a trailing ``/v1``. The readiness
    endpoint lives above that prefix, so appending blindly would probe
    ``/v1/api/tags`` and report a healthy runtime as down.
    """
    base = base_url.strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base + _READINESS_PATH


def _probe(base_url: str) -> bool:
    """Return True when the configured runtime answers within budget.

    Every failure mode collapses to False on purpose: DNS failure, refused
    connection, TLS error, timeout and 5xx are all "do not route here", and
    distinguishing them would only tempt a caller into treating some of them
    as routable.
    """
    timeout = httpx.Timeout(
        connect=_CONNECT_TIMEOUT_S,
        read=_READ_TIMEOUT_S,
        write=_READ_TIMEOUT_S,
        pool=_CONNECT_TIMEOUT_S,
    )
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(_readiness_url(base_url))
        return response.status_code < 400
    except Exception:
        # Intentionally broad: the question is binary, and any exception is a
        # "no". Narrowing this would let a new httpx error type propagate into
        # the chat path, which is exactly the coupling this module removes.
        return False


def local_runtime_enabled() -> bool:
    """Has the Owner enabled local-runtime engines for production routing?

    Pure configuration read — no network, no cache, no registry. Fail-closed:
    anything not explicitly truthy is False, including unset and empty.
    """
    return (os.environ.get(_ADMIN_ENABLED_ENV) or "").strip().lower() in _TRUTHY


def local_runtime_healthy() -> bool:
    """Is the configured local runtime reachable right now?

    Returns False when the runtime is unconfigured, unreachable, or slow past
    the bounded budget. Never raises, never mutates registry or governance
    state, and never blocks longer than the connect+read budget.

    This is health ALONE. It deliberately says nothing about whether the engine
    may serve production traffic — see :func:`local_runtime_available`.
    """
    global _cached
    # Single-flight: the probe runs INSIDE the lock, so N concurrent callers
    # arriving on a cold or expired cache produce exactly one probe rather than
    # N. Releasing the lock before probing was measurably wrong — 12 concurrent
    # callers opened 12 sockets to the same endpoint and computed the same
    # answer 12 times.
    #
    # Waiters block for at most one probe budget, which they would have spent
    # probing anyway, and the caller reaches this off the event loop via
    # asyncio.to_thread, so no request coroutine is blocked. Deadlock is not
    # reachable: the lock is acquired in this function only, never re-entered,
    # and `_probe` cannot call back into it.
    with _lock:
        cached = _cached
        if cached is not None and (time.monotonic() - cached[0]) < _CACHE_TTL_S:
            return cached[1]

        configured = (os.environ.get(_BASE_URL_ENV) or "").strip()
        if not configured:
            # Unknown is not optimism. Without a configured endpoint there is
            # nothing to prove reachable, so the engine stays ineligible.
            available = False
            log.warning("runtime_availability scope=local outcome=unconfigured available=false")
        else:
            available = _probe(configured)
            log.info(
                "runtime_availability scope=local outcome=%s available=%s",
                "reachable" if available else "unreachable",
                available,
            )

        _cached = (time.monotonic(), available)
        return available


def local_runtime_available() -> bool:
    """May a local-runtime engine take production traffic right now?

    The conjunction the Owner locked: administratively enabled AND healthy AND
    not already busy. The third term was added 2026-08-06: a queued turn is a
    turn the user waits for, and waiting behind invisible work is worse than
    being answered by the next rung of the ladder.
    Callers keep consulting this one function, so adding the administrative
    dimension changed no routing code — the composition happens here.

    Health is evaluated even while administratively disabled, and reported. It
    costs one cached, bounded probe per window and answers the question an
    operator actually asks when the flag is off: *is the runtime ready for me
    to turn it back on?* Reporting `local_runtime_healthy=true` alongside
    `local_admin_enabled=false` says "policy is holding this back, not the
    network" — a distinction that is invisible if health is never measured.
    """
    admin_enabled = local_runtime_enabled()
    healthy = local_runtime_healthy()
    saturated = local_runtime_saturated()
    effective = admin_enabled and healthy and not saturated
    # OWASP A09: booleans only. The configured endpoint can be a private
    # tailnet address, so it never appears here.
    log.info(
        "runtime_availability scope=local local_admin_enabled=%s "
        "local_runtime_healthy=%s local_runtime_saturated=%s "
        "local_effectively_available=%s",
        str(admin_enabled).lower(),
        str(healthy).lower(),
        str(saturated).lower(),
        str(effective).lower(),
    )
    return effective


__all__ = [
    "enter_local_turn",
    "leave_local_turn",
    "local_runtime_max_concurrency",
    "local_runtime_saturated",
    "reset_local_inflight",
    "local_runtime_available",
    "local_runtime_enabled",
    "local_runtime_healthy",
    "reset_availability_cache",
]
