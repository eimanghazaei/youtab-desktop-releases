"""KillSwitchMiddleware — enforces the platform-wide read-only mode.

When ``platform_kill_switch.armed = true``, every mutating request
(POST / PUT / PATCH / DELETE) returns
``503 Service Unavailable`` with a ``problem+json`` body carrying the
code ``kill_switch_active``. Safe methods (GET / HEAD / OPTIONS) pass
through unchanged, so reads keep working while the operator
investigates.

Design decisions:

* **DB hit per request would be expensive** — most requests are GETs
  and even mutations are short. We cache the (armed, checked_at)
  tuple at module scope with a 5-second TTL. Worst case, the platform
  keeps accepting mutations for up to 5 seconds after the switch is
  armed — acceptable trade-off for hot-path performance. The 5-second
  window is documented in the arm/disarm response.
* **Fail open, not closed.** If the DB is unreachable or the query
  raises, we let the request through. The middleware's job is to add
  a defensive layer, not to become a single point of failure that
  could itself take the platform down.
* **Allow-list.** The paths in ``_ALLOWLIST_PREFIXES`` MUST work even
  when armed — otherwise you cannot disarm. Kept as narrow as
  possible; every entry documents why it's on the list.

Registered in ``app.main`` after the security headers + rate limit
middlewares so that responses still carry HSTS and are rate-limited.
"""

from __future__ import annotations

import time

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

# Methods that pass through unconditionally — reads are always allowed
# under the kill switch. HEAD and OPTIONS are treated as reads (the
# latter matters for CORS preflight).
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# Paths that MUST work when armed. The list is intentionally narrow.
# Every entry has a "why it's here" note so future maintainers don't
# widen it accidentally.
_ALLOWLIST_PREFIXES: tuple[str, ...] = (
    # The kill switch endpoints themselves — otherwise you couldn't
    # disarm the switch you just armed.
    "/v1/superadmin/kill-switch",
    # Step-up MFA — needed to *arm* the switch in the first place,
    # and needed to disarm it. Without this the operator cannot get
    # the required grant.
    "/v1/auth/step-up",
    # Auth — the operator must be able to log in / refresh / log out
    # even when the platform is otherwise frozen. Login is nominally
    # a POST, so it hits this middleware.
    "/v1/auth/login",
    "/v1/auth/refresh",
    "/v1/auth/logout",
    # Health + metrics — never block observability, or you can't
    # tell what state the platform is in.
    "/health",
    "/healthz",
    "/metrics",
)


# Module-level cache: (armed, checked_at_epoch_seconds).
# Read+updated by exactly one path so no lock is required — the
# occasional race just means the "wrong" value is served for a few
# extra milliseconds, which is well within the documented 5-second
# TTL semantics.
_CACHE_TTL_SECONDS = 5.0
_cache: dict[str, float | bool] = {"armed": False, "checked_at": 0.0}


def _read_armed_from_db() -> bool:
    """Fetch the current armed state.

    Runs synchronously — the DB call is cheap (single-row SELECT on a
    primary-key indexed table). Wrapping it in an async DB driver would
    add complexity without material benefit for a call that runs at
    most once every 5 seconds.

    Any exception is swallowed and treated as "not armed" (fail open).
    See the module docstring for the rationale.
    """
    try:
        # Import inside the function to avoid making the middleware
        # module import the DB session at import time (which would
        # interfere with test bootstrap).
        from app.db.database import SessionLocal
        from app.db.kill_switch_models import KILL_SWITCH_ROW_ID, PlatformKillSwitch

        db = SessionLocal()
        try:
            row = (
                db.query(PlatformKillSwitch)
                .filter(PlatformKillSwitch.id == KILL_SWITCH_ROW_ID)
                .one_or_none()
            )
            return bool(row.armed) if row is not None else False
        finally:
            db.close()
    except Exception:
        return False


def _is_armed_cached() -> bool:
    now = time.monotonic()
    if now - float(_cache["checked_at"]) < _CACHE_TTL_SECONDS:
        return bool(_cache["armed"])
    armed = _read_armed_from_db()
    _cache["armed"] = armed
    _cache["checked_at"] = now
    return armed


def invalidate_kill_switch_cache() -> None:
    """Force the next request to re-read the state from the DB.

    Called by the arm / disarm routes so the flip takes effect within
    milliseconds instead of waiting up to the cache TTL.
    """
    _cache["checked_at"] = 0.0


class KillSwitchMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):  # type: ignore[override]
        method = request.method.upper()
        if method in _SAFE_METHODS:
            return await call_next(request)

        path = request.url.path or ""
        if any(path == p or path.startswith(f"{p}/") for p in _ALLOWLIST_PREFIXES):
            return await call_next(request)

        if not _is_armed_cached():
            return await call_next(request)

        # Kill switch is armed → 503 problem+json.
        return JSONResponse(
            status_code=503,
            content={
                "type": "about:blank",
                "title": "Service unavailable",
                "status": 503,
                "detail": "kill_switch_active",
                "code": "kill_switch_active",
                "message": (
                    "The platform is in emergency read-only mode. "
                    "Mutating requests are temporarily blocked. Reads "
                    "continue to work."
                ),
            },
            media_type="application/problem+json",
        )


__all__ = [
    "KillSwitchMiddleware",
    "invalidate_kill_switch_cache",
    "_ALLOWLIST_PREFIXES",
]
