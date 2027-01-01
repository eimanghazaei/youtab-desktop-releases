"""Owner-tier audit-log read surface.

``GET /v1/superadmin/audit-log``
    Return a page of ``auth_audit_log`` rows, newest first, with
    optional filters. Read-only. No step-up: reading the audit trail
    must never itself require step-up (see docstring in
    ``audit_log_schemas.py`` for the rationale).

Query parameters (all optional)
-------------------------------
* ``kind`` — exact ``kind`` match (e.g. ``pricing_updated``).
* ``kind_prefix`` — SQL ``LIKE 'prefix%'`` (e.g. ``ip_allowlist_``).
  Mutually exclusive with ``kind`` (422 if both).
* ``actor_user_id`` — filter by the actor (who did the action).
* ``user_id`` — filter by the target user.
* ``org_id`` — filter to one org. Omitting returns rows across ALL
  orgs, which is a super_admin-only privilege.
* ``from_ts`` / ``to_ts`` — ISO-8601. Half-open range
  ``[from_ts, to_ts)``.
* ``before_id`` — cursor: fetch rows with ``id < before_id``.
* ``limit`` — page size, clamped to ``[1, 200]`` (default 50).

OWASP mapping
-------------
* A01 Broken Access Control — ``require_super_admin()`` gate.
* A09 Logging Failures — this endpoint IS the OWASP A09 playback
  surface for the whole platform.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from app.auth.dependencies import require_super_admin
from app.db.database import SessionLocal
from app.superadmin import audit_log_service as svc
from app.superadmin.audit_log_schemas import AuditLogEntry, AuditLogPage
from fastapi import APIRouter, Depends, HTTPException, Query, status

router = APIRouter(prefix="/v1/superadmin/audit-log", tags=["superadmin"])


def _parse_iso(v: str | None, field_name: str) -> datetime | None:
    """Parse an ISO-8601 string; raise 422 on malformed input."""
    if v is None or v == "":
        return None
    try:
        # Accept trailing 'Z' as UTC per RFC 3339, since Python 3.11
        # datetime.fromisoformat supports it, but be safe on older
        # inputs by normalising.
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
    response_model=AuditLogPage,
    summary="Paginated audit-log read (super_admin only).",
)
def list_audit_log_route(
    _actor: Annotated[dict, Depends(require_super_admin())],
    kind: str | None = Query(default=None, max_length=128),
    kind_prefix: str | None = Query(default=None, max_length=64),
    actor_user_id: str | None = Query(default=None, max_length=128),
    user_id: str | None = Query(default=None, max_length=128),
    org_id: str | None = Query(default=None, max_length=128),
    from_ts: str | None = Query(default=None, description="ISO-8601 UTC. Inclusive."),
    to_ts: str | None = Query(default=None, description="ISO-8601 UTC. Exclusive."),
    before_id: int | None = Query(default=None, ge=1),
    limit: int = Query(default=svc.DEFAULT_LIMIT, ge=1, le=svc.MAX_LIMIT),
) -> AuditLogPage:
    """Paginated audit-log read. Newest first. See module docstring."""
    from_dt = _parse_iso(from_ts, "from_ts")
    to_dt = _parse_iso(to_ts, "to_ts")

    db = SessionLocal()
    try:
        try:
            rows, next_before_id = svc.list_audit_log(
                db,
                kind=kind,
                kind_prefix=kind_prefix,
                actor_user_id=actor_user_id,
                user_id=user_id,
                org_id=org_id,
                from_ts=from_dt,
                to_ts=to_dt,
                before_id=before_id,
                limit=limit,
            )
        except svc.FilterConflictError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"code": "filter_conflict", "detail": str(exc)},
            ) from exc

        # Distinct kinds present in this page — handy for the UI filter dropdown.
        kinds_in_page = sorted({r["kind"] for r in rows})
        items = [AuditLogEntry(**r) for r in rows]
        return AuditLogPage(
            items=items,
            next_before_id=next_before_id,
            page_size=len(items),
            kinds_in_page=kinds_in_page,
        )
    finally:
        db.close()


__all__ = ["router"]
