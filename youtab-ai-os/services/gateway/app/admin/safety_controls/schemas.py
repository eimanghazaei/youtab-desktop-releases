"""Phase 5.F — Pydantic schemas for the admin safety-controls API.

The shape closely follows the underlying ``voice_preferences`` row, but
exposes only the two operator-relevant columns plus the etag for
optimistic concurrency.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# Tightest reasonable minimum so super_admin can't slip in a placeholder
# like "x" or "test". Aligns with the design doc §8 "min 12 chars" rule.
MIN_JUSTIFICATION_LEN: int = 12


class SafetyControlsView(BaseModel):
    """Response body for GET ``/v1/admin/tenants/{org_id}/safety-controls``.

    ``etag`` is the sha256 hex of ``updated_at`` ISO-string (or of the
    sentinel ``"absent"`` when no row exists yet). The PATCH endpoint
    requires this value in the ``If-Match`` header.
    """

    org_id: str
    safety_strict: bool
    jurisdiction_override: str | None
    etag: str
    updated_at: str | None
    row_exists: bool


class SafetyControlsPatch(BaseModel):
    """Request body for PATCH ``/v1/admin/tenants/{org_id}/safety-controls``.

    All fields are optional EXCEPT ``justification``. Sending neither
    ``safety_strict`` nor ``jurisdiction_override`` is a no-op (still
    audited if a row UPDATE actually happens — which it won't, so
    the route returns 200 with the current view).
    """

    safety_strict: bool | None = None
    jurisdiction_override: str | None = Field(
        default=None,
        description=(
            "ISO-2 country code, or empty string to clear. "
            "Must be on the allow-list from app.voice.jurisdictions._REGIME_BY_COUNTRY."
        ),
    )
    justification: str = Field(
        min_length=MIN_JUSTIFICATION_LEN,
        description=(
            "Free-form reason for the change. Recorded verbatim in "
            "auth_audit_log.payload.justification. Required."
        ),
    )
    ticket_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional reference (e.g. Jira/Linear ticket).",
    )

    @model_validator(mode="after")
    def _normalise(self) -> SafetyControlsPatch:
        # Normalise empty-string jurisdiction → None (= clear override).
        # The route layer handles the None semantics separately.
        if self.jurisdiction_override is not None:
            stripped = self.jurisdiction_override.strip().upper()
            self.jurisdiction_override = stripped or None
        return self


class SafetyControlsHistoryItem(BaseModel):
    """One row of the audit-trail history endpoint."""

    id: int
    kind: str
    actor_user_id: str | None
    payload: dict[str, Any] | None
    ip_address: str | None
    user_agent: str | None
    request_id: str | None
    created_at: str


class JurisdictionInfo(BaseModel):
    """Single entry in the jurisdiction allow-list lookup."""

    country_code: str
    regime: Literal["one_party", "two_party", "hybrid", "unknown"]


# ---------------------------------------------------------------------------
# Phase 5.F.1.2 — admin MFA recovery
# ---------------------------------------------------------------------------


MIN_RECOVERY_JUSTIFICATION_LEN: int = 12
MIN_RECOVERY_TICKET_ID_LEN: int = 1


class MfaRecoveryRequest(BaseModel):
    """Request body for POST /v1/admin/tenants/{org_id}/users/{user_id}/mfa/recover."""

    justification: str = Field(
        min_length=MIN_RECOVERY_JUSTIFICATION_LEN,
        description=(
            "Free-form reason for the recovery. Recorded verbatim in "
            "auth_audit_log.payload.justification. Required, min 12 chars."
        ),
    )
    ticket_id: str = Field(
        min_length=MIN_RECOVERY_TICKET_ID_LEN,
        max_length=64,
        description=(
            "MANDATORY ticket/case reference (unlike 5.F where it is "
            "optional). MFA recovery requires an out-of-band paper trail."
        ),
    )
    skip_email_notification: bool = Field(
        default=False,
        description=(
            "Super_admin override — skip the user-notification email. "
            "Only for testing; production calls MUST leave this False so the "
            "authoritative transition always creates a durable notification intent."
        ),
    )


class MfaRecoveryResponse(BaseModel):
    """Response body when recovery succeeds (HTTP 200)."""

    target_user_id: str
    previous_status: str
    actions_taken: list[str]
    revoked_sessions: int
    invalidated_codes: int
    audit_row_id: int | None
    next_step_for_user: str


# ---------------------------------------------------------------------------
# Phase 5.F.1.3 — dual-control / four-eye approval
# ---------------------------------------------------------------------------


class MfaRecoveryPendingResponse(BaseModel):
    """202 Accepted shape — returned when four-eye mode is on and a
    new pending request has been recorded."""

    request_id: str
    status: str  # always "pending" at submit time
    target_user_id: str
    org_id: str
    requested_by_user_id: str
    requested_at: str
    expires_at: str
    approval_endpoint: str
    next_step_for_admin: str


class RecoveryQueueItem(BaseModel):
    """One row of the GET /v1/admin/mfa-recovery-requests list."""

    request_id: str
    org_id: str
    target_user_id: str
    requested_by_user_id: str
    status: str
    justification: str
    ticket_id: str
    requested_at: str
    expires_at: str


class RecoveryRequestDetail(BaseModel):
    """GET /v1/admin/mfa-recovery-requests/{id} response shape."""

    request_id: str
    org_id: str
    target_user_id: str
    requested_by_user_id: str
    approved_by_user_id: str | None
    status: str
    justification: str
    ticket_id: str
    deny_reason: str | None
    requested_at: str
    expires_at: str
    approved_at: str | None
    denied_at: str | None
    executed_at: str | None


class ApproveRecoveryRequest(BaseModel):
    """POST /v1/admin/mfa-recovery-requests/{id}/approve body.

    ``confirmed_target_user_id`` MUST equal the request's
    ``target_user_id`` (which itself was set from the path
    ``{user_id}`` at submit time). Anti-rubber-stamp defence per
    Phase 5.F.1.3 §2.7 — the approver must have OPENED the request
    detail to copy the UUID; literal-text muscle-memory does not
    defeat this gate.
    """

    confirmed_target_user_id: str = Field(
        min_length=1,
        description=(
            "Must exactly equal the request's target_user_id. The "
            "approver demonstrates they read the request by copying "
            "the target's user_id and pasting it here."
        ),
    )


class DenyRecoveryRequest(BaseModel):
    """POST /v1/admin/mfa-recovery-requests/{id}/deny body."""

    reason: str = Field(
        min_length=MIN_RECOVERY_JUSTIFICATION_LEN,
        description=(
            "Reason for denial, ≥12 chars. Recorded on the request "
            "row and in auth_audit_log."
        ),
    )


# ---------------------------------------------------------------------------
# Phase 5.F.1.4.b — IP allow-list per super_admin
# ---------------------------------------------------------------------------


MIN_LABEL_LEN: int = 1
MAX_LABEL_LEN: int = 128
MIN_DISABLE_REASON_LEN: int = 1


class IpAllowlistEntryRequest(BaseModel):
    """POST /v1/admin/super-admin-ip-allowlist body.

    ``target_user_id`` defaults to the caller's own user_id. Only
    super_admins can specify a different value (route-layer check).
    """

    cidr: str = Field(
        min_length=1,
        max_length=64,
        description=(
            "CIDR block in dotted-quad/prefix (IPv4) or "
            "colon-hex/prefix (IPv6). Validated by ipaddress.ip_network() "
            "at write time. Prefixes shorter than /8 (IPv4) or /16 "
            "(IPv6) are rejected as cidr_too_broad."
        ),
    )
    label: str = Field(
        min_length=MIN_LABEL_LEN,
        max_length=MAX_LABEL_LEN,
        description="Free-form identifier — 'office', 'home VPN', etc.",
    )
    target_user_id: str | None = Field(
        default=None,
        description=(
            "Defaults to the caller's own user_id. Set explicitly to "
            "create an entry for another super_admin."
        ),
    )
    expires_at: str | None = Field(
        default=None,
        description=(
            "Optional ISO-8601 timestamp at which the entry should "
            "auto-expire. Subject to the §5 #9 last-entry sweep "
            "protection invariant."
        ),
    )
    notes: str | None = Field(
        default=None,
        max_length=4096,
        description="Optional free-form notes.",
    )


class IpAllowlistEntryResponse(BaseModel):
    """Single allow-list row in API responses."""

    id: str
    user_id: str
    cidr: str
    cidr_family: str
    label: str
    status: str
    created_by_user_id: str
    created_at: str | None
    expires_at: str | None
    last_used_at: str | None
    expires_at_overdue: bool
    disabled_at: str | None
    disabled_by_user_id: str | None
    disabled_reason: str | None
    notes: str | None


class DisableEntryRequest(BaseModel):
    """DELETE /v1/admin/super-admin-ip-allowlist/{entry_id} body."""

    reason: str | None = Field(
        default=None,
        max_length=4096,
        description="Free-form reason for disabling (recorded in audit).",
    )
    acknowledge_lockout: bool = Field(
        default=False,
        description=(
            "Required True when disabling your OWN last active entry — "
            "explicit acknowledgement that this will lock you out of "
            "privileged routes until you add a new entry (via localhost "
            "bypass or another super_admin) or until enforcement is "
            "disabled via env flag."
        ),
    )
