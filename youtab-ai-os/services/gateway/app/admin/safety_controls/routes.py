"""Phase 5.F — admin safety-controls API surface.

All routes gated by ``require_super_admin()``. ``tenant_admin`` cannot
read or write these endpoints (the values are a Youtab-internal
control, not tenant-self-service).

Errors map to RFC 7807 problem+json via the global handler installed
in :mod:`app.main`. The HTTPException ``detail`` carries a structured
dict that the global handler unpacks.
"""
from __future__ import annotations

from typing import Annotated

from app.admin.safety_controls import ip_allowlist as ip_svc
from app.admin.safety_controls import mfa_recovery as recovery_svc
from app.admin.safety_controls import service as svc
from app.admin.safety_controls.schemas import (
    ApproveRecoveryRequest,
    DenyRecoveryRequest,
    DisableEntryRequest,
    IpAllowlistEntryRequest,
    IpAllowlistEntryResponse,
    JurisdictionInfo,
    MfaRecoveryPendingResponse,
    MfaRecoveryRequest,
    RecoveryQueueItem,
    RecoveryRequestDetail,
    SafetyControlsHistoryItem,
    SafetyControlsPatch,
    SafetyControlsView,
)
from app.auth.dependencies import require_super_admin
from app.auth.mfa_service import MfaNotEnrolled, has_valid_step_up
from app.db.database import SessionLocal
from app.db.org_models import Organization
from app.security.trusted_proxies import get_client_ip
from app.voice.jurisdictions import list_allowed_jurisdictions
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session

router = APIRouter(
    prefix="/v1/admin",
    tags=["admin/safety-controls"],
)


def _problem(code: str, http: int, detail: str) -> HTTPException:
    """Shape the HTTPException so the RFC 7807 handler renders well."""
    return HTTPException(
        status_code=http,
        detail={"code": code, "detail": detail},
    )


def _request_ctx(request: Request) -> dict[str, str | None]:
    """Pull IP / UA / request-id from the incoming request for audit."""
    return {
        "ip_address": (request.client.host if request.client else None),
        "user_agent": request.headers.get("user-agent"),
        "request_id": request.headers.get("x-request-id"),
    }


def _ensure_tenant_exists(db: Session, org_id: str) -> None:
    org = db.query(Organization).filter(Organization.id == org_id).first()
    if org is None:
        raise _problem("tenant_not_found", 404, f"tenant {org_id!r} not found")


def _snapshot_to_view(snap: svc.SafetyControlsSnapshot) -> SafetyControlsView:
    return SafetyControlsView(
        org_id=snap.org_id,
        safety_strict=snap.safety_strict,
        jurisdiction_override=snap.jurisdiction_override,
        etag=snap.etag,
        updated_at=snap.updated_at,
        row_exists=snap.row_exists,
    )


# ---------------------------------------------------------------------------
# Phase 5.F.1.4.b — IP allow-list + step-up helpers for privileged routes.
# Run BEFORE step-up MFA + service logic (§5 #1 enforcement order invariant).
# The IP check has bootstrap grace + localhost bypass + env-flag toggle baked
# in, so it cannot create a permanent lockout.
# ---------------------------------------------------------------------------


_STEP_UP_SCOPE_IP_ALLOWLIST: str = "admin_ip_allowlist"


def _enforce_ip_allowlist(
    request: Request,
    actor: dict,
    route_label: str,
    db: Session,
) -> None:
    """Phase 5.F.1.4.b — run the IP allow-list check before step-up + route
    logic. Raises 403 ip_not_allowed if the client IP is not in the actor's
    active allow-list (subject to bootstrap grace, localhost bypass, and
    the env-flag toggle)."""
    actor_user_id = actor.get("user_id") or "unknown"
    client_ip = get_client_ip(request)
    ctx = _request_ctx(request)
    allowed, _reason = ip_svc.is_ip_allowed_for_super_admin(
        db,
        actor_user_id=actor_user_id,
        client_ip=client_ip,
        route_label=route_label,
        ip_address=ctx["ip_address"],
        user_agent=ctx["user_agent"],
        request_id=ctx["request_id"],
    )
    if not allowed:
        raise _problem(
            "ip_not_allowed",
            status.HTTP_403_FORBIDDEN,
            (
                f"Source IP {client_ip} is not in your super_admin "
                "allow-list. Add it via POST "
                "/v1/admin/super-admin-ip-allowlist (from an already-allowed "
                "IP) or contact another super_admin."
            ),
        )


def _require_step_up_for_ip_allowlist(actor: dict, db: Session) -> None:
    """Require a valid step-up MFA grant with scope 'admin_ip_allowlist'.
    Raises 403 step_up_required otherwise. Distinct scope from
    mfa_recovery / mfa_recovery_approval so a single TOTP grant doesn't
    cover all three privileged surfaces."""
    actor_user_id = actor.get("user_id") or "unknown"
    if not has_valid_step_up(
        db, user_id=actor_user_id, scope=_STEP_UP_SCOPE_IP_ALLOWLIST
    ):
        raise _problem(
            "step_up_required",
            status.HTTP_403_FORBIDDEN,
            (
                f"Step-up MFA required (scope={_STEP_UP_SCOPE_IP_ALLOWLIST}). "
                "POST /v1/auth/mfa/step-up with the matching scope first."
            ),
        )


def _entry_to_response(row) -> IpAllowlistEntryResponse:
    """Convert an ORM allow-list row to the API response model."""
    d = ip_svc.entry_to_dict(row)
    return IpAllowlistEntryResponse(**d)


@router.get(
    "/tenants/{org_id}/safety-controls",
    response_model=SafetyControlsView,
)
def get_safety_controls(
    org_id: str,
    actor: Annotated[dict, Depends(require_super_admin())],
) -> SafetyControlsView:
    db: Session = SessionLocal()
    try:
        _ensure_tenant_exists(db, org_id)
        snap = svc.read_safety_controls(db, org_id=org_id)
        return _snapshot_to_view(snap)
    finally:
        db.close()


@router.patch(
    "/tenants/{org_id}/safety-controls",
    response_model=SafetyControlsView,
)
def patch_safety_controls_route(
    org_id: str,
    body: SafetyControlsPatch,
    request: Request,
    actor: Annotated[dict, Depends(require_super_admin())],
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
) -> SafetyControlsView:
    if not if_match:
        raise _problem(
            "precondition_required",
            status.HTTP_428_PRECONDITION_REQUIRED,
            "If-Match header is required",
        )
    ctx = _request_ctx(request)

    # Did the client explicitly send the jurisdiction_override key?
    # Pydantic v2: model_fields_set carries the set of field names that
    # were present in the input. (Defaults are NOT in this set.)
    jur_explicit = "jurisdiction_override" in body.model_fields_set

    db: Session = SessionLocal()
    try:
        _ensure_tenant_exists(db, org_id)
        try:
            snap = svc.patch_safety_controls(
                db,
                org_id=org_id,
                actor_user_id=actor.get("user_id") or "unknown",
                if_match=if_match,
                safety_strict=body.safety_strict,
                jurisdiction_override=body.jurisdiction_override,
                jurisdiction_override_explicit=jur_explicit,
                justification=body.justification,
                ticket_id=body.ticket_id,
                ip_address=ctx["ip_address"],
                user_agent=ctx["user_agent"],
                request_id=ctx["request_id"],
            )
        except svc.PreconditionFailed as exc:
            raise _problem(
                "precondition_failed",
                status.HTTP_412_PRECONDITION_FAILED,
                str(exc),
            )
        except svc.JurisdictionNotAllowed as exc:
            raise _problem(
                "jurisdiction_not_allowed",
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                str(exc),
            )
        except svc.StrictRelaxationBlocked as exc:
            raise _problem(
                "strict_mode_relaxation_blocked",
                status.HTTP_409_CONFLICT,
                str(exc),
            )
        return _snapshot_to_view(snap)
    finally:
        db.close()


@router.get(
    "/tenants/{org_id}/safety-controls/history",
    response_model=list[SafetyControlsHistoryItem],
)
def get_history(
    org_id: str,
    actor: Annotated[dict, Depends(require_super_admin())],
    limit: int = 50,
    before_id: int | None = None,
) -> list[SafetyControlsHistoryItem]:
    db: Session = SessionLocal()
    try:
        _ensure_tenant_exists(db, org_id)
        items = svc.list_history(db, org_id=org_id, limit=limit, before_id=before_id)
        return [SafetyControlsHistoryItem(**item) for item in items]
    finally:
        db.close()


@router.get(
    "/safety-controls/jurisdictions",
    response_model=list[JurisdictionInfo],
)
def get_allowed_jurisdictions(
    actor: Annotated[dict, Depends(require_super_admin())],
) -> list[JurisdictionInfo]:
    return [JurisdictionInfo(**j) for j in list_allowed_jurisdictions()]


# ---------------------------------------------------------------------------
# Phase 5.F.1.2 — admin MFA recovery for strict-tenant users
# ---------------------------------------------------------------------------


@router.post(
    "/tenants/{org_id}/users/{user_id}/mfa/recover",
)
def recover_user_mfa_route(
    org_id: str,
    user_id: str,
    body: MfaRecoveryRequest,
    request: Request,
    actor: Annotated[dict, Depends(require_super_admin())],
):
    """POST /v1/admin/tenants/{org_id}/users/{user_id}/mfa/recover.

    Super_admin-only. Requires a valid ``mfa_recovery`` step-up grant
    (super_admin's own TOTP, within the last 5 min). Force-disables
    the target user's MFA, invalidates recovery codes, revokes
    sessions, sets ``must_change_password=True``, and sends a
    durable notification intent in the same transaction, then attempts email
    delivery. Delivery failure is visible and retryable; committed MFA security
    state is never rewound to match an uncertain provider outcome.

    See ``docs/progress/PHASE_05_F_1_2_DESIGN.md`` for the full
    threat model, invariants, and error vocabulary.
    """
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        _ensure_tenant_exists(db, org_id)
        # Phase 5.F.1.4.b — IP allow-list check before step-up.
        _enforce_ip_allowlist(request, actor, route_label="mfa.recover.submit", db=db)
        try:
            result = recovery_svc.recover_user_mfa(
                db,
                actor_user_id=actor.get("user_id") or "unknown",
                actor_username=actor.get("username"),
                target_org_id=org_id,
                target_user_id=user_id,
                body=body,
                ip=ctx["ip_address"],
                ua=ctx["user_agent"],
                request_id=ctx["request_id"],
            )
            # Phase 5.F.1.3: when four-eye is on, result is the 202
            # pending shape — return JSONResponse with explicit status.
            from fastapi.responses import JSONResponse
            if isinstance(result, MfaRecoveryPendingResponse):
                return JSONResponse(
                    status_code=status.HTTP_202_ACCEPTED,
                    content=result.model_dump(),
                )
            return result
        except recovery_svc.StepUpMissing as exc:
            raise _problem(
                "step_up_required",
                status.HTTP_403_FORBIDDEN,
                str(exc),
            )
        except recovery_svc.RateLimited as exc:
            code = f"rate_limited_{exc.window}"
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": code,
                    "window": exc.window,
                    "cap": exc.cap,
                    "observed": exc.observed,
                    "message": (
                        f"Super_admin MFA recovery cap ({exc.cap} per "
                        f"{exc.window}) exceeded; observed {exc.observed}."
                    ),
                },
            )
        except recovery_svc.UserNotInTenant:
            raise _problem(
                "user_not_in_tenant",
                status.HTTP_404_NOT_FOUND,
                "User not found in this tenant.",
            )
        except recovery_svc.RequestAlreadyPending as exc:
            raise _problem(
                "request_already_pending",
                status.HTTP_409_CONFLICT,
                str(exc),
            )
        except MfaNotEnrolled:
            raise _problem(
                "mfa_not_enrolled",
                status.HTTP_404_NOT_FOUND,
                "Target user has no active MFA enrolment.",
            )
        except recovery_svc.RecoveryNotificationIndeterminate as exc:
            raise _problem(
                "notification_delivery_indeterminate",
                status.HTTP_503_SERVICE_UNAVAILABLE,
                f"MFA recovery committed; notification requires reconciliation. {exc}",
            )
        except recovery_svc.EmailDeliveryFailed as exc:
            raise _problem(
                "email_failed",
                status.HTTP_502_BAD_GATEWAY,
                f"MFA recovery committed; notification delivery failed and remains retryable. {exc}",
            )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Phase 5.F.1.3 — dual-control queue + detail + approve + deny
# ---------------------------------------------------------------------------


@router.get(
    "/mfa-recovery-requests",
    response_model=list[RecoveryQueueItem],
)
def list_recovery_queue_route(
    actor: Annotated[dict, Depends(require_super_admin())],
    limit: int = 50,
    before_id: str | None = None,
) -> list[RecoveryQueueItem]:
    """Paginated queue of pending recovery requests NOT submitted by
    the caller. Lazy-expires any pending rows past their 24h TTL."""
    db: Session = SessionLocal()
    try:
        return recovery_svc.list_recovery_queue(
            db,
            actor_user_id=actor.get("user_id") or "unknown",
            limit=limit,
            before_id=before_id,
        )
    finally:
        db.close()


@router.get(
    "/mfa-recovery-requests/{request_id}",
    response_model=RecoveryRequestDetail,
)
def get_recovery_request_detail_route(
    request_id: str,
    actor: Annotated[dict, Depends(require_super_admin())],
) -> RecoveryRequestDetail:
    db: Session = SessionLocal()
    try:
        try:
            return recovery_svc.get_recovery_request_detail(db, request_id=request_id)
        except recovery_svc.RequestNotFound:
            raise _problem(
                "request_not_found",
                status.HTTP_404_NOT_FOUND,
                "Recovery request not found.",
            )
    finally:
        db.close()


@router.post(
    "/mfa-recovery-requests/{request_id}/approve",
)
def approve_recovery_request_route(
    request_id: str,
    body: ApproveRecoveryRequest,
    request: Request,
    actor: Annotated[dict, Depends(require_super_admin())],
):
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        # Phase 5.F.1.4.b — IP allow-list check before step-up.
        _enforce_ip_allowlist(request, actor, route_label="mfa.recover.approve", db=db)
        try:
            return recovery_svc.approve_recovery_request(
                db,
                request_id=request_id,
                actor_user_id=actor.get("user_id") or "unknown",
                actor_username=actor.get("username"),
                confirmed_target_user_id=body.confirmed_target_user_id,
                ip=ctx["ip_address"],
                ua=ctx["user_agent"],
                request_id_hdr=ctx["request_id"],
            )
        except recovery_svc.RequestNotFound:
            raise _problem(
                "request_not_found",
                status.HTTP_404_NOT_FOUND,
                "Recovery request not found.",
            )
        except recovery_svc.SelfApprovalForbidden:
            raise _problem(
                "forbidden_self_approval",
                status.HTTP_403_FORBIDDEN,
                "You cannot approve your own request.",
            )
        except recovery_svc.TargetUserIdMismatch:
            raise _problem(
                "target_user_id_mismatch",
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                "confirmed_target_user_id does not match the request's target_user_id.",
            )
        except recovery_svc.StepUpMissing as exc:
            raise _problem(
                "step_up_required",
                status.HTTP_403_FORBIDDEN,
                str(exc),
            )
        except recovery_svc.RequestExpired:
            raise _problem(
                "request_expired",
                status.HTTP_410_GONE,
                "Recovery request has expired (24h TTL).",
            )
        except recovery_svc.RequestAlreadyResolved:
            raise _problem(
                "request_already_resolved",
                status.HTTP_409_CONFLICT,
                "Another approver beat us to a terminal state.",
            )
        except recovery_svc.StaleRequest as exc:
            raise _problem(
                "stale_request",
                status.HTTP_409_CONFLICT,
                str(exc),
            )
        except MfaNotEnrolled:
            raise _problem(
                "mfa_not_enrolled",
                status.HTTP_404_NOT_FOUND,
                "Target user has no active MFA enrolment.",
            )
        except recovery_svc.RecoveryNotificationIndeterminate as exc:
            raise _problem(
                "notification_delivery_indeterminate",
                status.HTTP_503_SERVICE_UNAVAILABLE,
                f"MFA recovery committed; notification requires reconciliation. {exc}",
            )
        except recovery_svc.EmailDeliveryFailed as exc:
            raise _problem(
                "email_failed",
                status.HTTP_502_BAD_GATEWAY,
                f"MFA recovery committed; notification delivery failed and remains retryable. {exc}",
            )
    finally:
        db.close()


@router.post(
    "/mfa-recovery-requests/{request_id}/deny",
    response_model=RecoveryRequestDetail,
)
def deny_recovery_request_route(
    request_id: str,
    body: DenyRecoveryRequest,
    request: Request,
    actor: Annotated[dict, Depends(require_super_admin())],
) -> RecoveryRequestDetail:
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        # Phase 5.F.1.4.b — IP allow-list check (deny path also gates).
        _enforce_ip_allowlist(request, actor, route_label="mfa.recover.deny", db=db)
        try:
            return recovery_svc.deny_recovery_request(
                db,
                request_id=request_id,
                actor_user_id=actor.get("user_id") or "unknown",
                reason=body.reason,
                ip=ctx["ip_address"],
                ua=ctx["user_agent"],
                request_id_hdr=ctx["request_id"],
            )
        except recovery_svc.RequestNotFound:
            raise _problem(
                "request_not_found",
                status.HTTP_404_NOT_FOUND,
                "Recovery request not found.",
            )
        except recovery_svc.SelfApprovalForbidden:
            raise _problem(
                "forbidden_self_approval",
                status.HTTP_403_FORBIDDEN,
                "You cannot deny your own request.",
            )
        except recovery_svc.RequestAlreadyResolved:
            raise _problem(
                "request_already_resolved",
                status.HTTP_409_CONFLICT,
                "Another approver beat us to a terminal state.",
            )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Phase 5.F.1.4.b — super_admin IP allow-list management routes
# ---------------------------------------------------------------------------


@router.get(
    "/super-admin-ip-allowlist/me",
    response_model=list[IpAllowlistEntryResponse],
)
def list_my_ip_allowlist_route(
    request: Request,
    actor: Annotated[dict, Depends(require_super_admin())],
    include_disabled: bool = False,
) -> list[IpAllowlistEntryResponse]:
    """GET /v1/admin/super-admin-ip-allowlist/me — list the caller's own
    allow-list entries. Read-only; no IP check applied (a super_admin can
    always SEE their own list from anywhere — they just can't EXERCISE
    entries from a disallowed IP)."""
    db: Session = SessionLocal()
    try:
        actor_user_id = actor.get("user_id") or "unknown"
        rows = ip_svc.list_entries_for_user(
            db, user_id=actor_user_id, include_disabled=include_disabled,
        )
        return [_entry_to_response(r) for r in rows]
    finally:
        db.close()


@router.get(
    "/super-admin-ip-allowlist/users/{user_id}",
    response_model=list[IpAllowlistEntryResponse],
)
def list_user_ip_allowlist_route(
    user_id: str,
    request: Request,
    actor: Annotated[dict, Depends(require_super_admin())],
    include_disabled: bool = False,
) -> list[IpAllowlistEntryResponse]:
    """GET /v1/admin/super-admin-ip-allowlist/users/{user_id} — list another
    super_admin's entries. Read-only; super_admin role is the only gate."""
    db: Session = SessionLocal()
    try:
        rows = ip_svc.list_entries_for_user(
            db, user_id=user_id, include_disabled=include_disabled,
        )
        return [_entry_to_response(r) for r in rows]
    finally:
        db.close()


@router.post(
    "/super-admin-ip-allowlist",
    response_model=IpAllowlistEntryResponse,
)
def add_ip_allowlist_entry_route(
    body: IpAllowlistEntryRequest,
    request: Request,
    actor: Annotated[dict, Depends(require_super_admin())],
) -> IpAllowlistEntryResponse:
    """POST /v1/admin/super-admin-ip-allowlist — add a new entry.
    Requires super_admin + IP check (with bootstrap + localhost escape
    hatches) + step-up MFA scope=admin_ip_allowlist."""
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        # 1. IP allow-list check (with bootstrap grace + localhost bypass).
        _enforce_ip_allowlist(request, actor, route_label="ip_allowlist.add", db=db)
        # 2. Step-up MFA.
        _require_step_up_for_ip_allowlist(actor, db)
        # 3. Resolve target_user_id (defaults to self).
        actor_user_id = actor.get("user_id") or "unknown"
        target_user_id = body.target_user_id or actor_user_id
        # 4. Parse optional expires_at.
        expires_at = None
        if body.expires_at:
            try:
                from datetime import datetime as _dt
                expires_at = _dt.fromisoformat(body.expires_at)
            except (ValueError, TypeError) as exc:
                raise _problem(
                    "invalid_expires_at",
                    status.HTTP_422_UNPROCESSABLE_ENTITY,
                    f"expires_at must be ISO-8601: {exc}",
                )
        try:
            row = ip_svc.add_entry(
                db,
                target_user_id=target_user_id,
                actor_user_id=actor_user_id,
                cidr=body.cidr,
                label=body.label,
                expires_at=expires_at,
                notes=body.notes,
                ip_address=ctx["ip_address"],
                user_agent=ctx["user_agent"],
                request_id=ctx["request_id"],
            )
        except ip_svc.InvalidCidr as exc:
            raise _problem(
                "invalid_cidr", status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)
            )
        except ip_svc.CidrTooBroad as exc:
            raise _problem(
                "cidr_too_broad", status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)
            )
        except ip_svc.AllowlistCapExceeded as exc:
            raise _problem(
                "allowlist_cap_exceeded", status.HTTP_409_CONFLICT, str(exc)
            )
        return _entry_to_response(row)
    finally:
        db.close()


@router.delete(
    "/super-admin-ip-allowlist/{entry_id}",
    response_model=IpAllowlistEntryResponse,
)
def disable_ip_allowlist_entry_route(
    entry_id: str,
    body: DisableEntryRequest,
    request: Request,
    actor: Annotated[dict, Depends(require_super_admin())],
) -> IpAllowlistEntryResponse:
    """DELETE /v1/admin/super-admin-ip-allowlist/{entry_id} soft-disable.

    Requires super_admin + IP check + step-up MFA. Disabling your OWN
    last active entry requires acknowledge_lockout=true in the body.
    """
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        _enforce_ip_allowlist(
            request, actor, route_label="ip_allowlist.disable", db=db,
        )
        _require_step_up_for_ip_allowlist(actor, db)
        actor_user_id = actor.get("user_id") or "unknown"
        try:
            row = ip_svc.disable_entry(
                db,
                entry_id=entry_id,
                actor_user_id=actor_user_id,
                acknowledge_lockout=body.acknowledge_lockout,
                reason=body.reason,
                ip_address=ctx["ip_address"],
                user_agent=ctx["user_agent"],
                request_id=ctx["request_id"],
            )
        except ip_svc.EntryNotFound:
            raise _problem(
                "entry_not_found",
                status.HTTP_404_NOT_FOUND,
                f"entry {entry_id!r} not found",
            )
        except ip_svc.LockoutPrevention as exc:
            raise _problem(
                "would_create_lockout",
                status.HTTP_409_CONFLICT,
                str(exc),
            )
        return _entry_to_response(row)
    finally:
        db.close()
