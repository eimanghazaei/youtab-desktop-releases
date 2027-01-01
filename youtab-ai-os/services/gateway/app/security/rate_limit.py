"""Fixed-window request limiter, keyed per caller.

``RATE_LIMIT`` requests per ``WINDOW_SECONDS``, counted against whatever key
the middleware supplies. The middleware decides who a caller is; this file
only counts.

Shared durable counting (ADR-0046)
----------------------------------
The counter used to be ``requests_store`` — a module-level dict that "lives as
long as the process". With ``--workers N`` that dict exists N times, so the
60/minute ceiling becomes 60/minute *per worker*: N times the intended rate,
enforced before authentication. ADR-0046 requires the limit to mean one thing at
any worker count, so the accounting moves into a shared PostgreSQL counter
(``app.agents.shared_enforcement``) keyed by ``(scope, caller, window)``. One row
is incremented atomically, so N workers share one 60/minute budget.

The public interface is unchanged: callers still call ``check_rate_limit(key)``
and get a bool. Which backend answers is chosen by ``SHARED_ENFORCEMENT_BACKEND``
(see ``app.agents.shared_enforcement.counters``). The default keeps the
in-process path, which is exactly correct while the gateway runs one worker; the
shared path is engaged by the same authorized change that raises the worker
count. If the shared backend is selected but momentarily unreachable, this module
logs a **named degradation** and falls back to the in-process counter rather than
failing every request closed (a pre-auth limiter that fails closed would lock out
the whole product on a database blip) — a degraded but still-enforcing limit, not
a removed one.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timezone
from time import time

from sqlalchemy.exc import SQLAlchemyError

log = logging.getLogger(__name__)

RATE_LIMIT = 60
WINDOW_SECONDS = 60

#: Enforcement domain for the HTTP request limiter in the shared counter table.
RATE_LIMIT_SCOPE = "rate_limit:http"

requests_store: defaultdict[str, list[float]] = defaultdict(list)

#: When the last full sweep ran. Module state, like the store itself.
_last_sweep: float = 0.0


class ScopedRateLimitUnavailable(RuntimeError):
    """The selected authenticated-operation limiter could not decide."""


def _sweep(now: float) -> None:
    """Forget callers whose whole window has passed.

    `requests_store` lives as long as the process. While every request in
    production shared one key that cost nothing; now that the key is the
    caller, a caller who never comes back would keep an entry forever, and the
    dict would grow with every address that ever reached the gateway.

    Pruning only the key being checked is not enough and looks like it is:
    the key in front of you is the one that is about to be rewritten anyway,
    while the ones that leak are precisely the ones nobody asks about again.

    Swept at most once a window, so the O(n) pass costs nothing per request
    and the store holds roughly "callers seen in the last two windows".
    """
    global _last_sweep
    _last_sweep = now
    stale = [
        key for key, hits in requests_store.items() if not hits or now - hits[-1] >= WINDOW_SECONDS
    ]
    for key in stale:
        del requests_store[key]


def _check_in_process(client_ip: str, *, limit: int | None = None) -> bool:
    """The original per-process sliding-window limiter.

    Retained as the default backend (correct under a single worker) and as the
    named-degradation fallback when the shared durable backend is unreachable.
    """
    now = time()
    effective_limit = RATE_LIMIT if limit is None else limit

    if now - _last_sweep >= WINDOW_SECONDS:
        _sweep(now)

    # `.get`, not `[...]`: `requests_store` is a defaultdict, so indexing it
    # inserts an empty list for any key merely asked about. A limiter that
    # grows its own store just by being consulted is the same leak by another
    # route — and every 429 goes through here.
    recent = [ts for ts in requests_store.get(client_ip, ()) if now - ts < WINDOW_SECONDS]

    if len(recent) >= effective_limit:
        requests_store[client_ip] = recent
        return False

    recent.append(now)
    requests_store[client_ip] = recent
    return True


def _check_shared(
    client_ip: str,
    *,
    scope: str = RATE_LIMIT_SCOPE,
    limit: int | None = None,
) -> bool:
    """Count this request against the shared durable counter.

    A fixed window: ``window_key`` is the window index, so a new window is a new
    row that starts from zero and old rows expire. The increment is one atomic
    conditional statement, so two workers on the same caller and window serialize
    on one row and share the single 60/minute budget.
    """
    from app.agents.shared_enforcement.counters import try_consume
    from app.db.database import SessionLocal

    now = time()
    effective_limit = RATE_LIMIT if limit is None else limit
    window_index = int(now // WINDOW_SECONDS)
    window_key = str(window_index)
    window_started_at = datetime.fromtimestamp(window_index * WINDOW_SECONDS, tz=timezone.utc)

    session = SessionLocal()
    try:
        result = try_consume(
            session,
            scope=scope,
            resource_key=client_ip,
            window_key=window_key,
            limit=effective_limit,
            amount=1,
            window_started_at=window_started_at,
            # Keep roughly "two windows" of rows, matching the in-process sweep,
            # then let them expire; correctness never depends on the prune.
            ttl_seconds=2 * WINDOW_SECONDS,
        )
        session.commit()
        return result.granted
    except SQLAlchemyError:
        session.rollback()
        raise
    finally:
        session.close()


def check_rate_limit(client_ip: str) -> bool:
    """True if this request is within the caller's limit; False to refuse (429).

    Same signature as before. Routes to the shared durable counter when
    ``SHARED_ENFORCEMENT_BACKEND=database``; otherwise (and on a named
    degradation if the shared backend is unreachable) uses the in-process
    counter.
    """
    from app.agents.shared_enforcement.counters import uses_shared_backend

    if not uses_shared_backend():
        return _check_in_process(client_ip)

    try:
        return _check_shared(client_ip)
    except SQLAlchemyError as exc:
        # Named degradation (ADR-0046 ND-07): the shared backend is momentarily
        # unavailable. Fall back to the in-process limit — still enforcing, just
        # per-process — rather than failing every pre-auth request closed.
        log.warning(
            "rate_limit: shared durable backend unavailable (%s: %s); "
            "degrading to in-process enforcement for this request",
            type(exc).__name__,
            exc,
        )
        return _check_in_process(client_ip)


def check_scoped_rate_limit(*, scope: str, resource_key: str, limit: int) -> bool:
    """Consume one unit from a named authenticated-operation budget.

    Unlike the pre-auth HTTP limiter, a shared-backend failure is fail-closed:
    an authenticated mutation must not become unbounded when its enforcement
    dependency is unavailable. An unavailable decision raises distinctly so
    callers do not misreport an infrastructure failure as quota exhaustion.
    """
    from app.agents.shared_enforcement.counters import uses_shared_backend

    process_key = f"{scope}\x00{resource_key}"
    if not uses_shared_backend():
        return _check_in_process(process_key, limit=limit)

    try:
        return _check_shared(resource_key, scope=scope, limit=limit)
    except SQLAlchemyError as exc:
        log.error(
            "rate_limit: scoped enforcement unavailable scope=%s error=%s",
            scope,
            type(exc).__name__,
        )
        raise ScopedRateLimitUnavailable(scope) from exc
