"""Phase B.2 — public register + verify routes.

Prefix: ``/v1/auth``. Two new endpoints, both unauthenticated by
design (this is the on-ramp to authentication):

* ``POST /register`` — take signup form data, send OTP email, return
  a ``pending_id`` the client uses on the verify screen.
* ``POST /verify``   — take pending_id + 6-digit code, create the
  users row, issue access + refresh tokens.

Login (``POST /login``) is *not* in this module — that ships in B.3.
Login page will be a placeholder stub in the frontend B.2.1 PR that
lands after this backend PR merges.

Response codes:

    200 { pending_id, expires_at, ttl_seconds }        # register success
    200 { access_token, refresh_token, user }           # verify success
    400 { code, detail }                                # validation
    404 { code, detail }                                # pending not found
    409 { code, detail }                                # already-registered, pending-exists
    429 { code, detail, retry_after_seconds? }          # rate-limit, max attempts
    502 { code, detail }                                # SMTP failure

The service layer raises ``RegisterError`` subclasses; the route
layer maps to HTTPException via :func:`_map_error`. All other flow
control (audit logging, DB writes) happens inside the service.
"""

from __future__ import annotations

from app.auth import register_service
from app.db.database import SessionLocal
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/auth", tags=["auth-register"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class RegisterRequest(BaseModel):
    """Public signup form payload.

    ``birth_date`` accepts either ISO 8601 (``YYYY-MM-DD``, the format
    the HTML ``<input type="date">`` element submits natively) or the
    legacy ``DD/MM/YYYY``. Server validates + parses either form.
    ``company_name`` is optional (personal vs business signup).
    """

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)
    password_confirm: str = Field(min_length=1, max_length=128)
    first_name: str = Field(min_length=1, max_length=128)
    last_name: str = Field(min_length=1, max_length=128)
    birth_date: str = Field(
        min_length=8,
        max_length=10,
        description="YYYY-MM-DD (ISO 8601) or DD/MM/YYYY",
    )
    company_name: str | None = Field(default=None, max_length=256)


class RegisterResponse(BaseModel):
    pending_id: str
    expires_at: str
    ttl_seconds: int
    message: str = "Check your email for a 6-digit verification code."


class VerifyRequest(BaseModel):
    pending_id: str = Field(min_length=1, max_length=64)
    code: str = Field(min_length=6, max_length=6, description="6-digit numeric OTP")


class VerifyUser(BaseModel):
    id: str
    email: str
    first_name: str
    last_name: str
    org_id: str
    role: str


class VerifyResponse(BaseModel):
    access_token: str
    refresh_token: str
    user: VerifyUser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _request_ctx(request: Request) -> dict[str, str | None]:
    return {
        "ip": (request.client.host if request.client else None),
        "ua": request.headers.get("user-agent"),
    }


def _map_error(exc: register_service.RegisterError) -> HTTPException:
    """Convert service-layer errors to HTTPException with structured detail."""
    detail: dict[str, object] = {
        "code": exc.code,
        "message": exc.message,
    }
    if isinstance(exc, register_service.RegisterRateLimitedError):
        detail["retry_after_seconds"] = exc.retry_after
    elif isinstance(exc, register_service.WeakPasswordError):
        detail["violations"] = exc.violations
    elif isinstance(exc, register_service.InvalidCodeError):
        detail["attempts_left"] = exc.attempts_left
    return HTTPException(status_code=exc.http_status, detail=detail)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/register", response_model=RegisterResponse)
async def register(req: RegisterRequest, request: Request) -> RegisterResponse:
    """Kick off a public signup. Two-phase-commit: no users row until verify."""
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        try:
            result = register_service.start_registration(
                db,
                email=str(req.email),
                password=req.password,
                password_confirm=req.password_confirm,
                first_name=req.first_name,
                last_name=req.last_name,
                birth_date_ddmmyyyy=req.birth_date,
                company_name=req.company_name,
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
            )
        except register_service.RegisterError as exc:
            raise _map_error(exc) from exc
    finally:
        db.close()

    return RegisterResponse(
        pending_id=result["pending_id"],
        expires_at=result["expires_at"],
        ttl_seconds=result["ttl_seconds"],
    )


@router.post("/verify", response_model=VerifyResponse)
async def verify(req: VerifyRequest, request: Request) -> VerifyResponse:
    """Verify OTP + create user + issue tokens."""
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        try:
            result = register_service.verify_registration(
                db,
                pending_id=req.pending_id,
                code=req.code,
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
            )
        except register_service.RegisterError as exc:
            raise _map_error(exc) from exc
    finally:
        db.close()

    user_data = result["user"]
    return VerifyResponse(
        access_token=result["access_token"],
        refresh_token=result["refresh_token"],
        user=VerifyUser(
            id=user_data["id"],
            email=user_data["email"],
            first_name=user_data["first_name"],
            last_name=user_data["last_name"],
            org_id=user_data["org_id"],
            role=user_data["role"],
        ),
    )
