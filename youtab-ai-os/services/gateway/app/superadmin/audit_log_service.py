"""Read-side query for the audit log.

Pure query logic, no auth, no HTTP context. Called by
``audit_log_routes.py`` after the RBAC gate has run.

The service returns a page of rows plus the cursor to fetch the next
page. Newest-first ordering is guaranteed by descending ``id`` — which
is a monotonic autoincrement — so the cursor is stable even if two
rows share ``occurred_at`` (e.g. a burst of writes inside one
transaction).

Filter semantics
----------------
* All filters are AND-combined.
* ``kind`` = exact match. ``kind_prefix`` = SQL ``LIKE 'prefix%'``.
  Cannot pass both (raises ``ValueError`` at the service edge).
* ``from_ts`` / ``to_ts`` are UTC-naive ISO-8601 strings or datetimes;
  ``from`` is inclusive, ``to`` is exclusive (standard half-open range).
* ``limit`` is clamped to [1, 200].
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from app.db.user_models import AuthAuditLog
from sqlalchemy import String, cast
from sqlalchemy.orm import Session

MAX_LIMIT = 200
DEFAULT_LIMIT = 50


class FilterConflictError(ValueError):
    """Raised when caller supplies mutually-exclusive filters."""


def _to_iso(v: Any) -> str | None:
    """Best-effort ISO-8601 serialisation. Returns None on falsy input."""
    if v is None:
        return None
    if isinstance(v, str):
        return v
    try:
        return v.isoformat()
    except AttributeError:
        return str(v)


def _serialise(row: AuthAuditLog) -> dict[str, Any]:
    """Convert one ORM row to the JSON-serialisable dict shape."""
    payload: dict[str, Any] | None
    if row.payload:
        try:
            parsed = json.loads(row.payload)
            # Guard against non-dict payloads (a caller stored a list, string, etc).
            payload = parsed if isinstance(parsed, dict) else {"_raw": parsed}
        except (TypeError, ValueError):
            # Malformed JSON — never 500; surface the raw string.
            payload = {"_raw": row.payload}
    else:
        payload = None
    return {
        "id": int(row.id),
        "org_id": row.org_id,
        "kind": row.kind,
        "user_id": row.user_id,
        "actor_user_id": row.actor_user_id,
        "payload": payload,
        "ip_address": row.ip_address,
        "user_agent": row.user_agent,
        "request_id": row.request_id,
        "occurred_at": _to_iso(row.occurred_at) or "",
    }


def list_audit_log(
    db: Session,
    *,
    kind: str | None = None,
    kind_prefix: str | None = None,
    actor_user_id: str | None = None,
    user_id: str | None = None,
    org_id: str | None = None,
    from_ts: datetime | None = None,
    to_ts: datetime | None = None,
    before_id: int | None = None,
    limit: int = DEFAULT_LIMIT,
) -> tuple[list[dict[str, Any]], int | None]:
    """Return (rows, next_before_id) — rows are newest-first.

    ``next_before_id`` is the cursor to fetch the next page. It's the
    ``id`` of the LAST item in the current page — or ``None`` when
    the current page did not fill ``limit`` (meaning we reached the tail).
    """
    if kind is not None and kind_prefix is not None:
        raise FilterConflictError(
            "Cannot supply both 'kind' and 'kind_prefix' — pick one.",
        )

    limit = max(1, min(int(limit), MAX_LIMIT))

    q = db.query(AuthAuditLog)

    if org_id is not None:
        q = q.filter(AuthAuditLog.org_id == org_id)
    if kind is not None:
        q = q.filter(AuthAuditLog.kind == kind)
    elif kind_prefix is not None:
        # LIKE 'prefix%' — safe from injection because bound parameter.
        q = q.filter(cast(AuthAuditLog.kind, String).like(f"{kind_prefix}%"))
    if actor_user_id is not None:
        q = q.filter(AuthAuditLog.actor_user_id == actor_user_id)
    if user_id is not None:
        q = q.filter(AuthAuditLog.user_id == user_id)
    if from_ts is not None:
        q = q.filter(AuthAuditLog.occurred_at >= from_ts)
    if to_ts is not None:
        q = q.filter(AuthAuditLog.occurred_at < to_ts)
    if before_id is not None:
        q = q.filter(AuthAuditLog.id < int(before_id))

    rows = q.order_by(AuthAuditLog.id.desc()).limit(limit).all()
    serialised = [_serialise(r) for r in rows]

    # Next cursor: only when the page filled — otherwise we reached the tail.
    next_before_id: int | None = None
    if len(serialised) == limit and serialised:
        next_before_id = serialised[-1]["id"]

    return serialised, next_before_id


__all__ = [
    "DEFAULT_LIMIT",
    "MAX_LIMIT",
    "FilterConflictError",
    "list_audit_log",
]
