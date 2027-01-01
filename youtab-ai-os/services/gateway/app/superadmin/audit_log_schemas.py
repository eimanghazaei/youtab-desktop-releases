"""Pydantic schemas for the Owner-tier audit-log read endpoint.

``GET /v1/superadmin/audit-log`` returns rows from the shared
``auth_audit_log`` table (see ``app.db.user_models.AuthAuditLog``) —
the same table every admin route already writes to. This is the
"black-box recorder" playback surface.

Design notes
------------
* No mutation, no step-up. RBAC (``super_admin``) is the sole gate;
  reading the audit trail must never itself require step-up (otherwise
  a compromised admin could suppress their own trail by revoking
  reviewers' step-up grants).
* ``payload`` is decoded to a native dict when possible; if the stored
  JSON is malformed we surface ``{"_raw": "..."}`` rather than 500 so
  a bad row never breaks pagination.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AuditLogEntry(BaseModel):
    """One row from ``auth_audit_log`` — the shape the operator sees."""

    id: int
    org_id: str
    kind: str
    user_id: str | None = None
    actor_user_id: str | None = None
    payload: dict[str, Any] | None = None
    ip_address: str | None = None
    user_agent: str | None = None
    request_id: str | None = None
    occurred_at: str  # ISO-8601 UTC


class AuditLogPage(BaseModel):
    """One page of audit rows plus a cursor for the next page.

    ``next_before_id`` is ``None`` when the page is the last one — the
    frontend uses it as the ``before_id`` query on the next request.
    """

    items: list[AuditLogEntry]
    next_before_id: int | None = None
    page_size: int
    kinds_in_page: list[str] = Field(
        default_factory=list,
        description=(
            "Distinct 'kind' values present in this page — useful for "
            "populating a filter dropdown without a second request."
        ),
    )


__all__ = ["AuditLogEntry", "AuditLogPage"]
