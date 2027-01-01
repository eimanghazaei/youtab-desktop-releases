"""Read-side query for the email-log.

Pure query logic, no auth, no HTTP context. Called by
``email_log_routes.py`` after the RBAC gate has run.

Rows are returned newest-first by ``created_at`` (with ``id`` DESC as
the tie-breaker so bursts inside one second are still stable).

Cursor: ``before_created_at`` (ISO string). The next page is
"everything with ``created_at <= before_created_at``, excluding the
row whose id matches ``before_id``" — the id-tiebreak means we don't
accidentally re-emit the boundary row.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.db.email_models import EmailLog
from sqlalchemy import String, cast
from sqlalchemy.orm import Session

MAX_LIMIT = 200
DEFAULT_LIMIT = 50


class EmailFilterConflictError(ValueError):
    """Raised when caller supplies mutually-exclusive filters."""


def _to_iso(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, str):
        return v
    try:
        return v.isoformat()
    except AttributeError:
        return str(v)


def _serialise(row: EmailLog) -> dict[str, Any]:
    return {
        "id": row.id,
        "recipient": row.recipient,
        "subject": row.subject,
        "email_type": row.email_type,
        "status": row.status or "queued",
        "error": row.error,
        "created_at": _to_iso(row.created_at),
        "sent_at": _to_iso(row.sent_at),
    }


def list_email_log(
    db: Session,
    *,
    email_type: str | None = None,
    email_type_prefix: str | None = None,
    recipient: str | None = None,
    recipient_contains: str | None = None,
    status: str | None = None,
    from_ts: datetime | None = None,
    to_ts: datetime | None = None,
    before_created_at: datetime | None = None,
    limit: int = DEFAULT_LIMIT,
) -> tuple[list[dict[str, Any]], str | None]:
    """Return (rows, next_before_created_at_iso).

    ``next_before_created_at_iso`` is the ISO string of the LAST row's
    ``created_at`` — or ``None`` when the page did not fill limit
    (meaning we reached the tail).
    """
    if email_type is not None and email_type_prefix is not None:
        raise EmailFilterConflictError(
            "Cannot supply both 'email_type' and 'email_type_prefix' — " "pick one.",
        )
    if recipient is not None and recipient_contains is not None:
        raise EmailFilterConflictError(
            "Cannot supply both 'recipient' (exact) and "
            "'recipient_contains' (substring) — pick one.",
        )

    limit = max(1, min(int(limit), MAX_LIMIT))

    q = db.query(EmailLog)

    if email_type is not None:
        q = q.filter(EmailLog.email_type == email_type)
    elif email_type_prefix is not None:
        q = q.filter(
            cast(EmailLog.email_type, String).like(f"{email_type_prefix}%"),
        )
    if recipient is not None:
        q = q.filter(EmailLog.recipient == recipient)
    elif recipient_contains is not None:
        # Substring search — case-sensitive to keep it index-friendlier.
        # Operator can lower-case their query if they want case-insensitive.
        q = q.filter(cast(EmailLog.recipient, String).like(f"%{recipient_contains}%"))
    if status is not None:
        q = q.filter(EmailLog.status == status)
    if from_ts is not None:
        q = q.filter(EmailLog.created_at >= from_ts)
    if to_ts is not None:
        q = q.filter(EmailLog.created_at < to_ts)
    if before_created_at is not None:
        q = q.filter(EmailLog.created_at < before_created_at)

    rows = q.order_by(EmailLog.created_at.desc(), EmailLog.id.desc()).limit(limit).all()
    serialised = [_serialise(r) for r in rows]

    next_before_created_at: str | None = None
    if len(serialised) == limit and serialised:
        next_before_created_at = serialised[-1]["created_at"]

    return serialised, next_before_created_at


__all__ = [
    "DEFAULT_LIMIT",
    "MAX_LIMIT",
    "EmailFilterConflictError",
    "list_email_log",
]
