"""Pydantic schemas for the Owner-tier email-log read endpoint.

``GET /v1/superadmin/email-log`` returns rows from the shared
``email_logs`` table (see ``app.db.email_models.EmailLog``) — the
"outbound blackbox" every email flow (OTP, password reset, admin
recovery notifications, etc.) already writes to.

Design notes
------------
* No mutation, no step-up. RBAC (``super_admin``) is the sole gate.
* PII is in this table by design (recipient email, subject). The
  ``require_super_admin`` gate assumes the caller is trusted to see
  PII on the platform. Non-super_admin roles must never reach this
  route.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class EmailLogEntry(BaseModel):
    """One row from ``email_logs``."""

    id: str
    recipient: str
    subject: str
    email_type: str
    status: str
    error: str | None = None
    created_at: str | None = None  # ISO-8601 UTC
    sent_at: str | None = None  # ISO-8601 UTC


class EmailLogPage(BaseModel):
    """One page of email-log rows plus a cursor for the next page.

    ``next_before_created_at`` is the ISO timestamp of the last row —
    the frontend passes it as ``before_created_at`` on the next request.
    (We paginate by ``created_at`` here because ``id`` is a UUID/string,
    not a monotonic integer like ``auth_audit_log.id``.)
    """

    items: list[EmailLogEntry]
    next_before_created_at: str | None = None
    page_size: int
    types_in_page: list[str] = Field(
        default_factory=list,
        description=(
            "Distinct 'email_type' values present in this page — useful "
            "for populating a filter dropdown without a second request."
        ),
    )
    statuses_in_page: list[str] = Field(default_factory=list)


__all__ = ["EmailLogEntry", "EmailLogPage"]
