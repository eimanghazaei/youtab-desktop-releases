"""Phone-number verification HTTP routes (Phase 5 + 5.A).

Endpoints (prefix ``/v1/voice/verified-numbers``):

- ``POST /start``   — issue an OTP. Body: phone_number, optional
                      display_name + channel + locale.
- ``POST /check``   — submit the code. Body: phone_number + code.
- ``GET  /``        — list verified numbers (current tenant; tenant_admins
                      can pass ?user_id= to filter).
- ``DELETE /{id}``  — remove a verified number.

All endpoints require an authenticated user (any role except viewer).
Tenant scoping is implicit — the caller's ``tenant_id`` is the only
namespace they can touch.

Phase 5.A note: errors raised by the verification service are the
canonical :class:`ChannelError` / :class:`ChannelConfigError`. The
legacy ``VerifyServiceError`` / ``VerifyConfigurationError`` names
subclass them, so a single ``except`` block per type covers both.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth.dependencies import (
    ROLE_VIEWER,
    require_any_role,
    ROLE_SUPER_ADMIN,
    ROLE_TENANT_ADMIN,
    ROLE_OPERATOR,
)
from app.db.database import SessionLocal
from app.voice import verify_service
from app.voice.verification import ChannelConfigError, ChannelError

router = APIRouter(prefix="/v1/voice/verified-numbers", tags=["voice-verified-numbers"])


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class StartVerificationRequest(BaseModel):
    phone_number: str = Field(min_length=8, max_length=24)
    display_name: str | None = Field(default=None, max_length=128)
    channel: str = Field(default="sms")
    locale: str | None = Field(default=None, max_length=8)


class CheckVerificationRequest(BaseModel):
    phone_number: str = Field(min_length=8, max_length=24)
    code: str = Field(min_length=4, max_length=12)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _request_ctx(request: Request) -> dict:
    return {
        "ip": (request.client.host if request.client else None),
        "ua": request.headers.get("user-agent"),
        "request_id": request.headers.get("x-request-id"),
    }


def _require_authenticated_writer() -> Callable[..., Any]:
    """Operator+ can manage their own; tenant_admin+ can manage all."""
    return require_any_role(ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN, ROLE_OPERATOR)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/start")
async def start(
    req: StartVerificationRequest,
    request: Request,
    actor=Depends(_require_authenticated_writer()),
) -> dict:
    db: Session = SessionLocal()
    try:
        try:
            return verify_service.start(
                db,
                org_id=actor["tenant_id"],
                user_id=actor["user_id"],
                phone_number=req.phone_number,
                display_name=req.display_name,
                channel=req.channel,
                locale=req.locale,
                audit_ctx=_request_ctx(request),
            )
        except verify_service.RateLimited as exc:
            raise HTTPException(
                status_code=429,
                detail={
                    "code": exc.code,
                    "retry_after_seconds": exc.retry_after,
                },
            )
        except verify_service.VerificationAlreadyApproved:
            raise HTTPException(status_code=409, detail="already_verified")
        except ChannelConfigError as exc:
            # Operator misconfiguration; surface plainly so they can fix env.
            raise HTTPException(
                status_code=503,
                detail={"code": exc.code, "message": exc.message},
            )
        except ChannelError as exc:
            raise HTTPException(
                status_code=exc.http_status or 502,
                detail={"code": exc.code, "message": exc.message},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    finally:
        db.close()


@router.post("/check")
async def check(
    req: CheckVerificationRequest,
    request: Request,
    actor=Depends(_require_authenticated_writer()),
) -> dict:
    db: Session = SessionLocal()
    try:
        try:
            return verify_service.check(
                db,
                org_id=actor["tenant_id"],
                user_id=actor["user_id"],
                phone_number=req.phone_number,
                code=req.code,
                audit_ctx=_request_ctx(request),
            )
        except verify_service.RateLimited as exc:
            raise HTTPException(
                status_code=429,
                detail={"code": exc.code, "retry_after_seconds": exc.retry_after},
            )
        except verify_service.VerificationNotFound:
            raise HTTPException(
                status_code=404, detail="no_verification_in_flight"
            )
        except verify_service.VerificationAlreadyApproved:
            raise HTTPException(status_code=409, detail="already_verified")
        except ChannelConfigError as exc:
            raise HTTPException(
                status_code=503,
                detail={"code": exc.code, "message": exc.message},
            )
        except ChannelError as exc:
            raise HTTPException(
                status_code=exc.http_status or 400,
                detail={"code": exc.code, "message": exc.message},
            )
    finally:
        db.close()


@router.get("/")
async def list_verified(
    user_id: str | None = Query(default=None),
    actor=Depends(_require_authenticated_writer()),
) -> list[dict]:
    """List verified numbers for the current tenant.

    Operators see only their own (``user_id`` param ignored). Tenant
    admins + super admins see the whole tenant; passing ``?user_id=...``
    filters to one user.
    """
    db: Session = SessionLocal()
    try:
        is_admin = actor["role"] in (ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN)
        if is_admin:
            target_user = user_id  # may be None → list all
        else:
            target_user = actor["user_id"]
        return verify_service.list_for(
            db, org_id=actor["tenant_id"], user_id=target_user
        )
    finally:
        db.close()


@router.delete("/{verification_id}")
async def remove(
    verification_id: str,
    request: Request,
    actor=Depends(_require_authenticated_writer()),
) -> dict:
    db: Session = SessionLocal()
    try:
        try:
            is_admin = actor["role"] in (ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN)
            verify_service.remove(
                db,
                org_id=actor["tenant_id"],
                user_id=None if is_admin else actor["user_id"],
                verification_id=verification_id,
                audit_ctx=_request_ctx(request),
            )
            return {"ok": True}
        except verify_service.VerificationNotFound:
            raise HTTPException(status_code=404, detail="not_found")
    finally:
        db.close()
