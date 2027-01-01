"""Phase B.3.a — FastAPI dependency for step-up-gated routes.

Kept in its own module so that :mod:`app.auth.dependencies` (which is
the identity + role layer) stays focused on session identity, and the
step-up scope check lives next to the step-up service that mints and
validates the tokens.

Usage in a destructive route::

    from app.auth.step_up_dep import require_step_up
    from app.auth.step_up_models import SCOPE_ADMIN_WRITE

    @router.post("/create", dependencies=[Depends(require_step_up(SCOPE_ADMIN_WRITE))])
    async def create_admin(...):
        ...

The dependency:

1. Reads the ``X-Step-Up-Token`` header (case-insensitive, per HTTP
   spec). Body / query fallbacks are intentionally not supported — the
   header discipline keeps the token from being accidentally logged in
   URL access logs (OWASP A09).
2. Requires a valid access-token JWT via
   :func:`app.auth.dependencies.get_current_user` (raises 401 if not).
3. Delegates the actual verification to
   :func:`app.auth.step_up_service.verify_step_up_token`, which checks
   ``type=='step_up'``, scope match, ``sub`` = current user, and expiry.
4. Raises :class:`fastapi.HTTPException` 403 on any failure with a
   stable ``detail.code`` = ``step_up_required`` so the UI can trigger
   the OTP re-prompt.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from app.auth.dependencies import get_current_user
from app.auth.step_up_service import (
    StepUpTokenInvalidError,
    verify_step_up_token,
)
from fastapi import Depends, Header, HTTPException, Request


async def _extract_body_token(request: Request) -> str | None:
    """Best-effort read of a ``step_up_token`` field from a JSON body.

    Phase B.3.c.3-cors-fix workaround: Cloudflare's Transform Rule sets
    a fixed ``Access-Control-Allow-Headers`` list at the edge and does
    not include ``X-Step-Up-Token``. Until the CF rule is updated
    (task #28), the frontend also passes the token inside the JSON
    body of destructive requests. This helper looks it up there.

    Silent-fail semantics: if the body cannot be read or parsed we
    return ``None`` and let the caller raise the standard
    ``step_up_required`` error — we never crash on an unrelated body
    shape.
    """
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return None
    content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip()
    if content_type != "application/json":
        return None
    try:
        # Starlette caches the body so calling .body() a second time
        # (from the route handler's pydantic model) does not stall.
        raw = await request.body()
    except Exception:
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    tok = payload.get("step_up_token")
    if isinstance(tok, str) and tok:
        return tok
    return None


def require_step_up(scope: str) -> Callable[..., Awaitable[dict]]:
    """Return a FastAPI dep that enforces a valid step-up token for
    ``scope``. The returned callable is fresh per invocation so pytest
    fixtures can override it independently across routes."""

    async def _dep(
        request: Request,
        current: dict = Depends(get_current_user),
        x_step_up_token: str | None = Header(default=None, alias="X-Step-Up-Token"),
    ) -> dict:
        # Preferred path: header. Fallback: body field (CORS workaround
        # — see _extract_body_token docstring).
        token = x_step_up_token or await _extract_body_token(request)
        if not token:
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "step_up_required",
                    "message": "This action requires a fresh step-up confirmation.",
                    "required_scope": scope,
                },
            )
        try:
            verify_step_up_token(
                token,
                expected_scope=scope,
                caller_id=current.get("user_id", ""),
            )
        except StepUpTokenInvalidError as exc:
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "step_up_invalid",
                    "message": str(exc),
                    "required_scope": scope,
                },
            ) from exc
        return current

    return _dep


__all__ = ["require_step_up"]
