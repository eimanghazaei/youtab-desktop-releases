"""Phase B.3.a — step-up MFA HTTP routes.

Two endpoints, both authenticated (requires a valid access-token JWT):

* ``POST /v1/auth/step-up/request`` — starts the step-up flow. Body
  contains the desired scope and, for the hardened scopes
  (``hard_delete``, ``kill_switch``), a fresh password re-entry.
  Server issues a 6-digit OTP to the caller's own email and returns a
  ``pending_id``.
* ``POST /v1/auth/step-up/confirm`` — validates the code and mints a
  short-lived HS256 step-up JWT that downstream destructive routes
  consume via the ``require_step_up(scope)`` FastAPI dep.

Response codes:

    200 { pending_id, expires_at, ttl_seconds, scope }        # request success
    200 { step_up_token, scope, expires_at }                  # confirm success
    400 { code, message }                                     # validation / invalid code
    401 { code, message }                                     # password mismatch
    404 { code, message }                                     # pending not found / expired
    429 { code, message, retry_after_seconds? }               # rate limited / max attempts

Every error path from the service layer maps 1:1 to a
:class:`fastapi.HTTPException` via :func:`_map_error`.
"""

from __future__ import annotations

from app.auth import step_up_service
from app.auth.dependencies import get_current_user_row
from app.db.database import SessionLocal
from app.db.user_models import User
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/auth/step-up", tags=["auth-step-up"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class StepUpRequestBody(BaseModel):
    """Client → server payload for ``POST /request``.

    ``scope`` values are enforced by the service against the
    :mod:`app.auth.step_up_models` catalogue. ``password`` is optional
    at the schema level so we can return the specific ``password_required``
    error code instead of a generic 422 from pydantic when the caller
    picks a hardened scope.
    """

    scope: str = Field(min_length=1, max_length=32)
    password: str | None = Field(default=None, min_length=1, max_length=128)


class StepUpRequestResponse(BaseModel):
    pending_id: str
    expires_at: str  # ISO 8601 UTC
    ttl_seconds: int
    scope: str


class StepUpConfirmBody(BaseModel):
    pending_id: str = Field(min_length=1, max_length=64)
    code: str = Field(min_length=6, max_length=6, description="6-digit numeric OTP")


class StepUpConfirmResponse(BaseModel):
    step_up_token: str
    scope: str
    expires_at: str  # ISO 8601 UTC


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _request_ctx(request: Request) -> dict[str, str | None]:
    return {
        "ip": (request.client.host if request.client else None),
        "ua": request.headers.get("user-agent"),
    }


def _map_error(exc: step_up_service.StepUpError) -> HTTPException:
    """Translate a service-layer error into an HTTPException."""
    detail: dict[str, object] = {
        "code": exc.code,
        "message": exc.message,
    }
    if isinstance(exc, step_up_service.StepUpRateLimitedError):
        detail["retry_after_seconds"] = exc.retry_after
    if isinstance(exc, step_up_service.StepUpInvalidCodeError):
        detail["attempts_left"] = exc.attempts_left
    return HTTPException(status_code=exc.http_status, detail=detail)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/request", response_model=StepUpRequestResponse)
async def step_up_request(
    req: StepUpRequestBody,
    request: Request,
    caller: User = Depends(get_current_user_row),
) -> StepUpRequestResponse:
    """Start a step-up flow. Requires a valid access-token JWT."""
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        try:
            result = step_up_service.request_step_up(
                db,
                caller=caller,
                scope=req.scope,
                password=req.password,
                ip=ctx["ip"],
                user_agent=ctx["ua"],
            )
        except step_up_service.StepUpError as exc:
            raise _map_error(exc) from exc
    finally:
        db.close()

    return StepUpRequestResponse(
        pending_id=result.pending_id,
        expires_at=result.expires_at.isoformat(),
        ttl_seconds=result.ttl_seconds,
        scope=result.scope,
    )


@router.post("/confirm", response_model=StepUpConfirmResponse)
async def step_up_confirm(
    req: StepUpConfirmBody,
    request: Request,
    caller: User = Depends(get_current_user_row),
) -> StepUpConfirmResponse:
    """Confirm the OTP + mint the step-up token."""
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        try:
            result = step_up_service.confirm_step_up(
                db,
                caller=caller,
                pending_id=req.pending_id,
                code=req.code,
                ip=ctx["ip"],
                user_agent=ctx["ua"],
            )
        except step_up_service.StepUpError as exc:
            raise _map_error(exc) from exc
    finally:
        db.close()

    return StepUpConfirmResponse(
        step_up_token=result.step_up_token,
        scope=result.scope,
        expires_at=result.expires_at.isoformat(),
    )


__all__ = ["router"]
