"""Errors raised under ``app.cognitive.timeline``."""
from __future__ import annotations

from app.cognitive.protocols.errors import CognitiveError


class CognitiveTimelineError(CognitiveError):
    error_code: str = "cognitive_timeline_error"


class TimelineEventInvalid(CognitiveTimelineError):
    error_code: str = "cognitive_timeline_event_invalid"
    http_status: int | None = 422


class TimelineUnavailable(CognitiveTimelineError):
    error_code: str = "cognitive_timeline_unavailable"
    http_status: int | None = 503


class CrossTenantTimelineRejected(CognitiveTimelineError):
    """Phase 6.2.2 — raised when a TimelineWriter operation attempts to
    persist a row whose ``tenant_id`` does not match the caller scope's
    ``tenant_id``.

    OWASP A01 defence at the timeline boundary. Mirrors the memory-bus
    :class:`app.memory.lineage.CrossTenantLineageRejected` discipline.
    """

    error_code: str = "cognitive_cross_tenant_timeline_rejected"
    http_status: int | None = 403

    def __init__(self, scope_tenant: str, row_tenant: str) -> None:
        super().__init__(
            f"cross-tenant timeline write rejected: "
            f"scope_tenant={scope_tenant!r} row_tenant={row_tenant!r}"
        )
        self.scope_tenant = scope_tenant
        self.row_tenant = row_tenant


__all__ = [
    "CrossTenantTimelineRejected",
    "CognitiveTimelineError",
    "TimelineEventInvalid",
    "TimelineUnavailable",
]
