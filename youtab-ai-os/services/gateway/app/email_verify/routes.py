"""HTTP routes for Phase 5.B email verification.

Prefix: ``/v1/email/verified``. Mirrors the shape of the Phase 5
phone-verification routes so SDKs see a symmetric surface:

* ``POST /start``      — issue an OTP email.
* ``POST /check``      — submit the 6-digit code.
* ``GET  /``           — list verified emails for the caller's tenant.
* ``DELETE /{id}``     — remove a verified-email row.

All endpoints are RBAC-gated to operator / tenant_admin / super_admin
(same shape as voice/verify_routes.py).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session

from app.auth.dependencies import (
    ROLE_OPERATOR,
    ROLE_SUPER_ADMIN,
    ROLE_TENANT_ADMIN,
    require_any_role,
)
from app.db.database import SessionLocal
from app.email_verify import service

router = APIRouter(
    prefix="/v1/email/verified",
    tags=["email-verified"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class StartEmailVerificationRequest(BaseModel):
    email: EmailStr
    display_name: str | None = Field(default=None, max_length=128)
    locale: str | None = Field(default=None, max_length=8)


class CheckEmailVerificationRequest(BaseModel):
    email: EmailStr
    code: str = Field(min_length=4, max_length=12)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_authenticated_writer() -> Callable[..., Any]:
    """Operator+ can manage their own; tenant_admin+ can manage all."""
    return require_any_role(ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN, ROLE_OPERATOR)


def _map_service_error(exc: Exception) -> HTTPException:
    """Centralise the error → HTTP mapping."""
    if isinstance(exc, service.RateLimited):
        return HTTPException(
            status_code=429,
            detail={"code": exc.code, "retry_after_seconds": exc.retry_after},
        )
    if isinstance(exc, service.VerificationAlreadyApproved):
        return HTTPException(status_code=409, detail="already_verified")
    if isinstance(exc, service.VerificationNotFound):
        return HTTPException(status_code=404, detail="not_found")
    if isinstance(exc, service.AddressSuppressed):
        return HTTPException(
            status_code=410,
            detail={"code": "address_suppressed", "message": str(exc)},
        )
    if isinstance(exc, service.InvalidEmail):
        return HTTPException(
            status_code=400, detail={"code": "invalid_email", "message": str(exc)}
        )
    if isinstance(exc, service.EmailVerifyError):
        return HTTPException(
            status_code=exc.http_status or 502,
            detail={"code": exc.code, "message": exc.message},
        )
    return HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/start")
async def start(
    req: StartEmailVerificationRequest,
    request: Request,  # noqa: ARG001 — reserved for future X-Request-Id correlation
    actor=Depends(_require_authenticated_writer()),
) -> dict:
    db: Session = SessionLocal()
    try:
        try:
            return service.start(
                db,
                org_id=actor["tenant_id"],
                user_id=actor["user_id"],
                email=str(req.email),
                display_name=req.display_name,
                locale=req.locale,
            )
        except (
            service.RateLimited,
            service.VerificationAlreadyApproved,
            service.AddressSuppressed,
            service.InvalidEmail,
            service.EmailVerifyError,
        ) as exc:
            raise _map_service_error(exc)
    finally:
        db.close()


@router.post("/check")
async def check(
    req: CheckEmailVerificationRequest,
    request: Request,  # noqa: ARG001
    actor=Depends(_require_authenticated_writer()),
) -> dict:
    db: Session = SessionLocal()
    try:
        try:
            return service.check(
                db,
                org_id=actor["tenant_id"],
                user_id=actor["user_id"],
                email=str(req.email),
                code=req.code,
            )
        except (
            service.RateLimited,
            service.VerificationNotFound,
            service.VerificationAlreadyApproved,
            service.InvalidEmail,
            service.EmailVerifyError,
        ) as exc:
            raise _map_service_error(exc)
    finally:
        db.close()


@router.get("/")
async def list_verified(
    user_id: str | None = Query(default=None),
    actor=Depends(_require_authenticated_writer()),
) -> list[dict]:
    """List verified emails for the current tenant.

    Operators see only their own (``user_id`` query param ignored).
    Tenant admins + super admins see the whole tenant; passing
    ``?user_id=...`` filters to one user.
    """
    db: Session = SessionLocal()
    try:
        is_admin = actor["role"] in (ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN)
        target_user = user_id if is_admin else actor["user_id"]
        return service.list_for(
            db, org_id=actor["tenant_id"], user_id=target_user
        )
    finally:
        db.close()


@router.delete("/{verification_id}")
async def remove(
    verification_id: str,
    actor=Depends(_require_authenticated_writer()),
) -> dict:
    db: Session = SessionLocal()
    try:
        try:
            is_admin = actor["role"] in (ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN)
            service.remove(
                db,
                org_id=actor["tenant_id"],
                user_id=None if is_admin else actor["user_id"],
                verification_id=verification_id,
            )
            return {"ok": True}
        except service.VerificationNotFound:
            raise HTTPException(status_code=404, detail="not_found")
    finally:
        db.close()
