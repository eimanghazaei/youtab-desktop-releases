"""Owner-tier email-log read surface.

``GET /v1/superadmin/email-log``
    Return a page of ``email_logs`` rows, newest first, with optional
    filters. Read-only. Same "no step-up on reads" rule as
    ``audit-log`` — see docstring in ``email_log_schemas.py``.

Query parameters (all optional)
-------------------------------
* ``email_type`` — exact match (e.g. ``otp``).
* ``email_type_prefix`` — SQL ``LIKE 'prefix%'`` (mutually exclusive
  with ``email_type``).
* ``recipient`` — exact recipient email.
* ``recipient_contains`` — substring search (mutually exclusive with
  ``recipient``).
* ``status`` — ``queued`` / ``sent`` / ``failed`` (or any custom value).
* ``from_ts`` / ``to_ts`` — ISO-8601 half-open range on ``created_at``.
* ``before_created_at`` — ISO-8601 cursor.
* ``limit`` — 1..200 (default 50).

OWASP mapping
-------------
* A01 Broken Access Control — ``require_super_admin()`` gate.
* A09 Logging Failures — playback surface for outbound email delivery.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from app.auth.dependencies import require_super_admin
from app.db.database import SessionLocal
from app.superadmin import email_log_service as svc
from app.superadmin.email_log_schemas import EmailLogEntry, EmailLogPage
from fastapi import APIRouter, Depends, HTTPException, Query, status

router = APIRouter(prefix="/v1/superadmin/email-log", tags=["superadmin"])


def _parse_iso(v: str | None, field_name: str) -> datetime | None:
    if v is None or v == "":
        return None
    try:
        norm = v.replace("Z", "+00:00") if v.endswith("Z") else v
        return datetime.fromisoformat(norm)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "invalid_datetime",
                "detail": f"{field_name} must be ISO-8601: {exc}",
            },
        ) from exc


@router.get(
    "",
    response_model=EmailLogPage,
    summary="Paginated email-log read (super_admin only).",
)
def list_email_log_route(
    _actor: Annotated[dict, Depends(require_super_admin())],
    email_type: str | None = Query(default=None, max_length=64),
    email_type_prefix: str | None = Query(default=None, max_length=32),
    recipient: str | None = Query(default=None, max_length=255),
    recipient_contains: str | None = Query(default=None, max_length=128),
    email_status: str | None = Query(
        default=None,
        max_length=32,
        alias="status",
        description="Filter by delivery status (queued/sent/failed).",
    ),
    from_ts: str | None = Query(default=None, description="ISO-8601 UTC. Inclusive."),
    to_ts: str | None = Query(default=None, description="ISO-8601 UTC. Exclusive."),
    before_created_at: str | None = Query(
        default=None,
        description="ISO-8601 cursor from previous page.",
    ),
    limit: int = Query(default=svc.DEFAULT_LIMIT, ge=1, le=svc.MAX_LIMIT),
) -> EmailLogPage:
    """Paginated email-log read. Newest first. See module docstring."""
    from_dt = _parse_iso(from_ts, "from_ts")
    to_dt = _parse_iso(to_ts, "to_ts")
    before_dt = _parse_iso(before_created_at, "before_created_at")

    db = SessionLocal()
    try:
        try:
            rows, next_cursor = svc.list_email_log(
                db,
                email_type=email_type,
                email_type_prefix=email_type_prefix,
                recipient=recipient,
                recipient_contains=recipient_contains,
                status=email_status,
                from_ts=from_dt,
                to_ts=to_dt,
                before_created_at=before_dt,
                limit=limit,
            )
        except svc.EmailFilterConflictError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"code": "filter_conflict", "detail": str(exc)},
            ) from exc

        types_in_page = sorted({r["email_type"] for r in rows if r["email_type"]})
        statuses_in_page = sorted({r["status"] for r in rows if r["status"]})
        items = [EmailLogEntry(**r) for r in rows]
        return EmailLogPage(
            items=items,
            next_before_created_at=next_cursor,
            page_size=len(items),
            types_in_page=types_in_page,
            statuses_in_page=statuses_in_page,
        )
    finally:
        db.close()


__all__ = ["router"]
