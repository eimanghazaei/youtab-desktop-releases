"""Phase 5.D — MFA + password-reset HTTP routes.

Prefix splits:

* ``/v1/auth/mfa``           — TOTP enrolment / verification / recovery
                               (auth required).
* ``/v1/auth/password-reset`` — public (no auth) — request a reset OTP
                                and confirm it.

The classic Phase 5.0 routes (``/v1/auth/login``, ``/me``, etc) are
unchanged. ``login`` does NOT yet enforce MFA at the protocol level;
that enforcement lands at sensitive admin endpoints via the
:func:`require_step_up` dependency in Phase 5.D.1. For now,
``/v1/auth/mfa/verify`` mints a step-up grant that admin routes can
consult.
"""
from __future__ import annotations

# Phase 5.F.1.4.c Commit 3a — WebAuthn-required gate at /verify.
from app.admin.safety_controls import audit_kinds as _wa_audit_kinds
from app.auth import mfa_service, password_reset_service
from app.auth.audit import record as _wa_audit_record
from app.auth.dependencies import (
    ROLE_OPERATOR,
    ROLE_SUPER_ADMIN,
    ROLE_TENANT_ADMIN,
    ROLE_VIEWER,
    require_any_role,
)
from app.auth.mfa_crypto import MfaCryptoConfigError
from app.db.database import SessionLocal
from app.db.user_models import User as _WaUser
from app.db.webauthn_models import (
    POLICY_REQUIRED as _WA_POLICY_REQUIRED,
)
from app.db.webauthn_models import (
    STATUS_ACTIVE as _WA_STATUS_ACTIVE,
)
from app.db.webauthn_models import (
    UserWebauthnCredential as _WaCredential,
)
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session

mfa_router = APIRouter(prefix="/v1/auth/mfa", tags=["mfa"])
reset_router = APIRouter(prefix="/v1/auth/password-reset", tags=["password-reset"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class StartEnrolmentResponse(BaseModel):
    otpauth_uri: str
    secret: str  # base32 — show to user so they can paste into apps that don't scan QR
    recovery_codes: list[str]  # plaintext, returned ONCE


class ConfirmRequest(BaseModel):
    code: str = Field(min_length=4, max_length=12)


class StepUpRequest(BaseModel):
    code: str = Field(min_length=4, max_length=12)
    scope: str = Field(default="default", max_length=64)


class RecoveryConsumeRequest(BaseModel):
    code: str = Field(min_length=4, max_length=24)


class ResetRequestBody(BaseModel):
    email: EmailStr
    locale: str | None = Field(default="en", max_length=8)


class ResetConfirmBody(BaseModel):
    email: EmailStr
    code: str = Field(min_length=4, max_length=12)
    new_password: str = Field(min_length=12, max_length=256)


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------


def _any_authenticated():
    return require_any_role(
        ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN, ROLE_OPERATOR, ROLE_VIEWER
    )


def _request_ctx(request: Request) -> dict:
    return {
        "ip": request.client.host if request.client else None,
        "ua": request.headers.get("user-agent"),
    }


# ---------------------------------------------------------------------------
# MFA endpoints (auth required)
# ---------------------------------------------------------------------------


@mfa_router.post("/enrol/start", response_model=StartEnrolmentResponse)
async def enrol_start(
    request: Request, actor=Depends(_any_authenticated())
) -> StartEnrolmentResponse:
    db: Session = SessionLocal()
    try:
        try:
            uri, secret, codes = mfa_service.start_enrolment(
                db,
                user_id=actor["user_id"],
                org_id=actor["tenant_id"],
                account_label=actor.get("email") or actor["user_id"],
                **_request_ctx(request),
            )
        except mfa_service.MfaAlreadyEnrolled:
            raise HTTPException(status_code=409, detail="already_enrolled")
        except MfaCryptoConfigError as exc:
            raise HTTPException(
                status_code=503, detail={"code": exc.code, "message": exc.message}
            )
        return StartEnrolmentResponse(
            otpauth_uri=uri, secret=secret, recovery_codes=codes
        )
    finally:
        db.close()


@mfa_router.post("/enrol/confirm")
async def enrol_confirm(
    req: ConfirmRequest, request: Request, actor=Depends(_any_authenticated())
) -> dict:
    db: Session = SessionLocal()
    try:
        try:
            mfa_service.confirm_enrolment(
                db, user_id=actor["user_id"], code=req.code,
                **_request_ctx(request),
            )
        except mfa_service.MfaNotEnrolled:
            raise HTTPException(status_code=404, detail="mfa_not_enrolled")
        except mfa_service.MfaInvalidCode:
            raise HTTPException(status_code=400, detail="invalid_code")
        return {"ok": True, "status": "active"}
    finally:
        db.close()


@mfa_router.post("/verify")
async def verify(
    req: StepUpRequest, request: Request, actor=Depends(_any_authenticated())
) -> dict:
    """Verify a TOTP code and mint a step-up grant for ``scope``.

    Falls through to recovery-code consumption if the submitted value
    has the recovery-code shape (8 chars + dash + 4 chars, etc.).
    """
    db: Session = SessionLocal()
    try:
        ctx = _request_ctx(request)
        # ----- Phase 5.F.1.4.c Commit 3a — conservative WebAuthn-required gate ----
        # Refuse this TOTP step-up only when BOTH:
        #   (a) user.webauthn_policy == 'webauthn_required', AND
        #   (b) user has ≥ 1 active WebAuthn credential.
        # If either fails, fall through to TOTP — this is the conservative
        # path that prevents accidental lockout (e.g. policy flipped to
        # 'required' before any credentials exist, or all credentials
        # disabled and policy not yet downgraded).
        _wa_user_row = db.query(_WaUser).filter(_WaUser.id == actor["user_id"]).first()
        if _wa_user_row is not None and getattr(_wa_user_row, "webauthn_policy", None) == _WA_POLICY_REQUIRED:
            _wa_active_count = (
                db.query(_WaCredential)
                .filter(
                    _WaCredential.user_id == actor["user_id"],
                    _WaCredential.status == _WA_STATUS_ACTIVE,
                )
                .count()
            )
            if _wa_active_count >= 1:
                _wa_audit_record(
                    db,
                    kind=_wa_audit_kinds.MFA_STEP_UP_REFUSED_WEBAUTHN_REQUIRED,
                    org_id=actor["tenant_id"],
                    user_id=actor["user_id"],
                    actor_user_id=actor["user_id"],
                    payload={
                        "scope": req.scope,
                        "policy": _WA_POLICY_REQUIRED,
                        "active_credential_count": int(_wa_active_count),
                    },
                    ip_address=ctx["ip"],
                    user_agent=ctx["ua"],
                    commit=True,
                )
                raise HTTPException(
                    status_code=403,
                    detail={
                        "code": "webauthn_required_for_this_user",
                        "message": (
                            "This user's webauthn_policy is 'webauthn_required'; "
                            "TOTP step-up is refused. Use POST /v1/auth/webauthn/step-up/start"
                            " + /finish instead."
                        ),
                    },
                )
        # ----- end Phase 5.F.1.4.c gate -----
        is_recovery = any(c.isalpha() or c == "-" for c in req.code)
        try:
            if is_recovery:
                mfa_service.consume_recovery_code(
                    db, user_id=actor["user_id"], code=req.code, **ctx,
                )
            else:
                mfa_service.verify(
                    db, user_id=actor["user_id"], code=req.code, **ctx,
                )
        except mfa_service.MfaNotEnrolled:
            raise HTTPException(status_code=404, detail="mfa_not_enrolled")
        except mfa_service.MfaLockedOut as exc:
            raise HTTPException(
                status_code=429,
                detail={"code": "mfa_locked_out", "retry_after_seconds": exc.retry_after},
            )
        except mfa_service.MfaInvalidCode:
            raise HTTPException(status_code=400, detail="invalid_code")

        grant = mfa_service.grant_step_up(
            db, user_id=actor["user_id"], org_id=actor["tenant_id"],
            scope=req.scope, method="recovery" if is_recovery else "totp", **ctx,
        )
        return {
            "ok": True,
            "scope": grant.scope,
            "expires_at": grant.expires_at.isoformat(),
            "ttl_seconds": int((grant.expires_at - grant.granted_at).total_seconds()),
        }
    finally:
        db.close()


@mfa_router.post("/recovery-codes/regenerate")
async def regenerate_codes(
    request: Request, actor=Depends(_any_authenticated())
) -> dict:
    db: Session = SessionLocal()
    try:
        try:
            codes = mfa_service.regenerate_recovery_codes(
                db, user_id=actor["user_id"], **_request_ctx(request),
            )
        except mfa_service.MfaNotEnrolled:
            raise HTTPException(status_code=404, detail="mfa_not_enrolled")
        return {"recovery_codes": codes, "count": len(codes)}
    finally:
        db.close()


@mfa_router.delete("")
async def disable_mfa(
    request: Request, actor=Depends(_any_authenticated())
) -> dict:
    db: Session = SessionLocal()
    try:
        try:
            mfa_service.disable(
                db, user_id=actor["user_id"], **_request_ctx(request),
            )
        except mfa_service.MfaNotEnrolled:
            raise HTTPException(status_code=404, detail="mfa_not_enrolled")
        except mfa_service.MfaDisableForbidden:
            # Phase 5.F.1 item 3 — strict-mode tenant; use 5.F.1.2 super_admin
            # recovery path instead. See docs/progress/PHASE_05_F_1_DESIGN.md §2.3
            # for the manual mitigation procedure.
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "forbidden_strict_mode",
                    "message": (
                        "MFA disable forbidden for strict-mode tenants. "
                        "Contact your administrator for recovery."
                    ),
                },
            )
        return {"ok": True, "status": "disabled"}
    finally:
        db.close()


@mfa_router.get("/status")
async def status(actor=Depends(_any_authenticated())) -> dict:
    db: Session = SessionLocal()
    try:
        from app.auth.mfa_models import UserMfaTotp
        row = (
            db.query(UserMfaTotp)
            .filter(UserMfaTotp.user_id == actor["user_id"])
            .first()
        )
        if row is None:
            return {"enrolled": False, "status": "not_enrolled"}
        return {
            "enrolled": row.status == "active",
            "status": row.status,
            "enrolment_started_at": row.enrolment_started_at.isoformat() if row.enrolment_started_at else None,
            "enrolment_confirmed_at": row.enrolment_confirmed_at.isoformat() if row.enrolment_confirmed_at else None,
            "last_verified_at": row.last_verified_at.isoformat() if row.last_verified_at else None,
        }
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Password-reset endpoints (NO auth — public).
# ---------------------------------------------------------------------------


@reset_router.post("/request")
async def reset_request(req: ResetRequestBody, request: Request) -> dict:
    """Issue a reset OTP if the email matches a user. Always returns 200
    to avoid leaking which addresses are registered."""
    db: Session = SessionLocal()
    try:
        try:
            return password_reset_service.request_reset(
                db, email=str(req.email), locale=req.locale or "en",
                ip=request.client.host if request.client else None,
                ua=request.headers.get("user-agent"),
            )
        except password_reset_service.ResetRateLimited as exc:
            # Translate to 429 with retry hint.
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "reset_rate_limited",
                    "retry_after_seconds": exc.retry_after,
                },
            )
    finally:
        db.close()


@reset_router.post("/confirm")
async def reset_confirm(req: ResetConfirmBody, request: Request) -> dict:
    db: Session = SessionLocal()
    try:
        try:
            return password_reset_service.confirm_reset(
                db, email=str(req.email), code=req.code,
                new_password=req.new_password,
                ip=request.client.host if request.client else None,
                ua=request.headers.get("user-agent"),
            )
        except password_reset_service.ResetInvalid as exc:
            raise HTTPException(status_code=400, detail={"code": exc.code})
        except password_reset_service.StepUpRequired:
            # Phase 5.F.1 item 4 — strict-tenant password reset requires
            # an active TOTP step-up grant (scope=password_reset).
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "step_up_required",
                    "required_scope": "password_reset",
                    "message": (
                        "Password reset requires step-up MFA for strict-mode "
                        "tenants. Complete a TOTP challenge first."
                    ),
                },
            )
        except ValueError as exc:
            # Password-policy violation from Phase 5.0's validator.
            raise HTTPException(
                status_code=400,
                detail={"code": "password_policy_violation", "message": str(exc)},
            )
    finally:
        db.close()


__all__ = ["mfa_router", "reset_router"]
