"""Phase B.1 — Google OAuth HTTP routes (thin layer).

Prefix: ``/v1/auth``. Three endpoints implementing the
Q1.c-Hardened OAuth flow decided 2026-07-12:

    GET  /oauth/google/authorize
        User-initiated. Sets the ``yt_oauth_session`` cookie
        (httpOnly + Secure + SameSite=Lax + Path scoped) and
        302-redirects to Google's consent screen.

    GET  /oauth/google/callback
        Google-initiated. Verifies state + PKCE + id_token +
        browser bind, resolves the Google 'sub' claim to a
        Youtab user (link existing / create new), mints an
        access + refresh token, and 302-redirects to
        SUCCESS_URL with ``?handoff_code=X``. On any failure,
        302-redirects to ERROR_URL with a safe error code
        (never leaks tokens or PII in the URL).

    POST /oauth/complete
        Frontend-initiated. Exchanges the single-use handoff
        code for the JSON token payload in the SAME shape as
        ``register_service.verify_registration`` — the frontend
        needs zero re-work to consume it.

All business logic lives in ``app.auth.oauth_service``. This
module is a thin translation layer between HTTP and the service.
No cryptography, no state management, no user lookup here.

──────────────────────────────────────────────────────────────
Cookie policy
──────────────────────────────────────────────────────────────

Name        : ``yt_oauth_session``
Value       : opaque 43-char base64url random (32 bytes entropy)
HttpOnly    : true (JS cannot read → XSS-safe)
Secure      : true in production (any HTTPS redirect_uri); false in
              dev (localhost). Auto-detected from GOOGLE_OAUTH_REDIRECT_URI.
SameSite    : Lax (must survive top-level GET redirect from Google)
Path        : /v1/auth/oauth  (scoped to the OAuth surface only)
Max-Age     : GOOGLE_OAUTH_SESSION_TTL_SECONDS (default 900 = 15 min)

The cookie is cleared (Max-Age=0) at ``/oauth/complete`` success
so the browser doesn't carry stale binding into the next flow.

──────────────────────────────────────────────────────────────
Error redirect policy (A09 info-leak prevention)
──────────────────────────────────────────────────────────────

Failure at any callback step redirects to:

    <ERROR_URL>?error=<stable_code>&request_id=<uuid>

The frontend shows a generic message and offers "try again" +
"contact support with this ID". The audit log carries the real
reason keyed by ``request_id``.

Stable codes: ``session_missing``, ``browser_bind_mismatch``,
``state_mismatch``, ``token_exchange_failed``, ``jwks_fetch_failed``,
``id_token_invalid``, ``email_not_verified``, ``config_error``,
``unexpected``.
"""

from __future__ import annotations

import re
import time
import uuid
from typing import Annotated
from urllib.parse import urlencode, urlsplit

from app.auth import db_users, oauth_service, sessions
from app.auth.dependencies import inference_workspace_binding
from app.auth.routes import refresh as account_refresh
from app.auth.schemas import RefreshRequest
from app.auth.tokens import ACCESS_TOKEN_TTL_MINUTES, create_inference_access_token
from app.db.database import SessionLocal
from fastapi import APIRouter, Cookie, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/auth/oauth", tags=["auth-oauth"])
native_router = APIRouter(prefix="/auth/native", tags=["auth-native"])

# ============================================================================
# Cookie constants
# ============================================================================

COOKIE_NAME = "yt_oauth_session"
COOKIE_PATH = "/v1/auth/oauth"

# ============================================================================
# Pydantic schemas
# ============================================================================


class CompleteRequest(BaseModel):
    """POST /oauth/complete body."""

    handoff_code: str = Field(min_length=16, max_length=128)


class CompleteUser(BaseModel):
    id: str
    email: str
    full_name: str = ""
    org_id: str
    role: str


class CompleteResponse(BaseModel):
    """Same shape as ``VerifyResponse`` from register_routes.py — zero
    frontend re-work needed."""

    access_token: str
    refresh_token: str
    user: CompleteUser


class NativeTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=16, max_length=128)
    code_verifier: str = Field(min_length=43, max_length=128)


class NativeRefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_token: str = Field(min_length=1, max_length=512)
    provider: str | None = Field(default=None, max_length=32)


# ============================================================================
# Helpers
# ============================================================================


def _request_ctx(request: Request) -> dict[str, str | None]:
    return {
        "ip": (request.client.host if request.client else None),
        "ua": request.headers.get("user-agent"),
        "accept_language": request.headers.get("accept-language"),
        "request_id": request.headers.get("x-request-id") or str(uuid.uuid4()),
    }


def _cookie_secure() -> bool:
    """Cookie ``Secure`` flag. True in production (HTTPS), false in
    localhost dev — auto-detected from ``GOOGLE_OAUTH_REDIRECT_URI``.

    NEVER read ``request.url.scheme`` for this — the scheme behind a
    Cloudflare TLS-terminating proxy is always ``http`` inside the
    container, which would leave the cookie unmarked in production.
    Anchor to the operator-declared redirect URI instead.
    """
    try:
        uri = oauth_service._get_redirect_uri()
    except oauth_service.OauthConfigError:
        return True  # fail safer if misconfigured
    return uri.startswith("https://")


def _set_session_cookie(response: Response, plaintext: str) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=plaintext,
        max_age=oauth_service._get_session_ttl_seconds(),
        path=COOKIE_PATH,
        httponly=True,
        secure=_cookie_secure(),
        samesite="lax",
    )


def _clear_session_cookie(response: Response) -> None:
    """Delete the OAuth session cookie post-consume. Belt & braces —
    it also expires naturally at Max-Age."""
    response.delete_cookie(
        key=COOKIE_NAME,
        path=COOKIE_PATH,
        httponly=True,
        secure=_cookie_secure(),
        samesite="lax",
    )


def _safe_error_redirect(error_code: str, request_id: str) -> RedirectResponse:
    """Build the failure redirect. Never leaks details in the URL."""
    try:
        base = oauth_service._get_error_url()
    except oauth_service.OauthConfigError:
        # If even the error URL is misconfigured, we cannot redirect.
        # Return an inline HTTP error so the operator notices immediately.
        raise HTTPException(
            status_code=500,
            detail={
                "code": "oauth_config_error",
                "message": "OAuth error URL is not configured. Contact operator.",
                "request_id": request_id,
            },
        ) from None
    sep = "&" if "?" in base else "?"
    return RedirectResponse(
        url=f"{base}{sep}error={error_code}&request_id={request_id}",
        status_code=302,
    )


def _map_error_code(exc: oauth_service.OauthError) -> str:
    """Map service-layer exception → stable public error code.

    Deliberately coarse — the frontend shows a friendly message; the
    audit log carries the real detail keyed by ``request_id``.
    """
    if isinstance(exc, oauth_service.OauthSessionMissingError):
        return "session_missing"
    if isinstance(exc, oauth_service.OauthBrowserBindMismatchError):
        return "browser_bind_mismatch"
    if isinstance(exc, oauth_service.OauthStateMismatchError):
        return "state_mismatch"
    if isinstance(exc, oauth_service.OauthGoogleTokenExchangeError):
        return "token_exchange_failed"
    if isinstance(exc, oauth_service.OauthJwksFetchError):
        return "jwks_fetch_failed"
    if isinstance(exc, oauth_service.OauthIdTokenInvalidError):
        return "id_token_invalid"
    if isinstance(exc, oauth_service.OauthEmailNotVerifiedError):
        return "email_not_verified"
    if isinstance(exc, oauth_service.OauthConfigError):
        return "config_error"
    if isinstance(exc, oauth_service.OauthRedirectNotAllowedError):
        return "config_error"
    return "unexpected"


def _native_error_redirect(
    native: dict[str, str] | None, error: str, request_id: str
) -> RedirectResponse:
    if native is None:
        return _safe_error_redirect(error, request_id)
    query = urlencode({"error": error, "state": native["state"]})
    return RedirectResponse(url=f"{native['redirect_uri']}?{query}", status_code=302)


# ============================================================================
# Route dependencies
# ============================================================================


def _db_dep() -> Session:
    """Per-request DB session. Callers must close after use — but
    FastAPI's dependency injection can't guarantee close on redirect
    responses, so routes create + close their own sessions inline."""
    return SessionLocal()  # pragma: no cover — routes manage lifecycle


# ============================================================================
# Endpoints
# ============================================================================


@router.get(
    "/google/authorize",
    summary="Start Google OAuth flow (sets session cookie + redirects to Google).",
)
async def google_authorize(request: Request) -> RedirectResponse:
    """Start a new Google OAuth authorization-code + PKCE flow.

    Emits the ``yt_oauth_session`` cookie and 302-redirects the
    browser to Google's consent screen. The user completes consent
    with Google, then Google 302s them back to /oauth/google/callback.

    Provider is fixed to ``google`` for this endpoint. Adding Apple
    later ships as ``GET /oauth/apple/authorize`` (Phase B.1.2).
    """
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        try:
            google_url, cookie_plaintext = oauth_service.build_authorize_url(
                db,
                user_agent=ctx["ua"],
                accept_language=ctx["accept_language"],
                ip_address=ctx["ip"],
                request_id=ctx["request_id"],
            )
        except oauth_service.OauthConfigError as exc:
            raise HTTPException(
                status_code=500,
                detail={
                    "code": exc.code,
                    "message": exc.message,
                    "request_id": ctx["request_id"],
                },
            ) from exc
    finally:
        db.close()

    resp = RedirectResponse(url=google_url, status_code=302)
    _set_session_cookie(resp, cookie_plaintext)
    return resp


@router.get(
    "/google/callback",
    summary="Google OAuth callback — verify + mint handoff, then redirect.",
)
async def google_callback(
    request: Request,
    code: Annotated[str | None, None] = None,
    state: Annotated[str | None, None] = None,
    error: Annotated[str | None, None] = None,
    yt_oauth_session: Annotated[str | None, Cookie(alias=COOKIE_NAME)] = None,
) -> RedirectResponse:
    """Google's redirect target.

    Query params (from Google):
      * ``code`` — authorization code (single-use, short-lived)
      * ``state`` — the exact state we generated at /authorize
      * ``error`` — set instead of code when the user denied consent

    Cookie:
      * ``yt_oauth_session`` — set by /authorize; ties this callback
        to that authorize's session row

    On any error → 302 redirect to ``GOOGLE_OAUTH_ERROR_URL`` with a
    stable ``?error=<code>&request_id=<uuid>``. NEVER leaks details.

    On success → 302 redirect to ``GOOGLE_OAUTH_SUCCESS_URL`` with
    ``?handoff_code=X``. Handoff code is single-use, 60-second TTL,
    browser-bound. Frontend then POSTs it to ``/oauth/complete``.
    """
    ctx = _request_ctx(request)
    context_db = SessionLocal()
    try:
        native = oauth_service.native_callback_context(context_db, yt_oauth_session)
    finally:
        context_db.close()

    # 1. User denied consent (Google-side abort).
    if error:
        return _native_error_redirect(native, "user_denied", ctx["request_id"] or "")

    # 2. Missing code or state — malformed callback.
    if not code or not state:
        return _native_error_redirect(native, "malformed_callback", ctx["request_id"] or "")

    db: Session = SessionLocal()
    try:
        try:
            handoff = oauth_service.handle_callback(
                db,
                code=code,
                state=state,
                browser_session_cookie=yt_oauth_session,
                user_agent=ctx["ua"],
                accept_language=ctx["accept_language"],
                ip_address=ctx["ip"],
                request_id=ctx["request_id"],
            )
        except oauth_service.OauthError as exc:
            return _native_error_redirect(native, _map_error_code(exc), ctx["request_id"] or "")
        except Exception:
            return _native_error_redirect(native, "unexpected", ctx["request_id"] or "")

        if isinstance(handoff, oauth_service.NativeHandoffRedirect):
            query = urlencode({"code": handoff.code, "state": handoff.state})
            return RedirectResponse(url=f"{handoff.redirect_uri}?{query}", status_code=302)

        # Success — build the redirect to the frontend handoff page.
        try:
            base = oauth_service._get_success_url()
        except oauth_service.OauthConfigError:
            return _safe_error_redirect("config_error", ctx["request_id"] or "")
    finally:
        db.close()

    sep = "&" if "?" in base else "?"
    return RedirectResponse(
        url=f"{base}{sep}handoff_code={handoff}",
        status_code=302,
    )


@router.post(
    "/complete",
    response_model=CompleteResponse,
    summary="Exchange the single-use handoff code for tokens.",
)
async def oauth_complete(
    req: CompleteRequest,
    request: Request,
    response: Response,
    yt_oauth_session: Annotated[str | None, Cookie(alias=COOKIE_NAME)] = None,
) -> CompleteResponse:
    """Frontend calls this after landing on ``GOOGLE_OAUTH_SUCCESS_URL``.

    Body:
      { "handoff_code": "<43-char base64url>" }

    Cookie required:
      ``yt_oauth_session`` — same one that flowed through /authorize
      and /callback. Enforces browser binding (defeats CSRF).

    Returns:
      Same JSON shape as the register/verify flow so the frontend can
      store tokens exactly as it does today.
    """
    ctx = _request_ctx(request)

    db: Session = SessionLocal()
    try:
        try:
            result = oauth_service.consume_handoff(
                db,
                handoff_code=req.handoff_code,
                browser_session_cookie=yt_oauth_session,
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
        except oauth_service.OauthError as exc:
            raise HTTPException(
                status_code=exc.http_status,
                detail={
                    "code": exc.code,
                    "message": exc.message,
                    "request_id": ctx["request_id"],
                },
            ) from exc
    finally:
        db.close()

    # Success — clear the OAuth session cookie (it has served its purpose).
    _clear_session_cookie(response)

    user_data = result["user"]
    return CompleteResponse(
        access_token=result["access_token"],
        refresh_token=result["refresh_token"],
        user=CompleteUser(
            id=user_data["id"],
            email=user_data["email"],
            full_name=user_data.get("full_name", "") or "",
            org_id=user_data["org_id"],
            role=user_data["role"],
        ),
    )


def _native_redirect_uri(value: str) -> bool:
    """Permit only the callback created by Desktop's ephemeral loopback listener."""
    try:
        parsed = urlsplit(value)
        return (
            parsed.scheme == "http"
            and parsed.hostname == "127.0.0.1"
            and parsed.port is not None
            and parsed.port > 0
            and parsed.path == "/callback"
            and not parsed.query
            and not parsed.fragment
            and parsed.username is None
            and parsed.password is None
        )
    except ValueError:
        return False


@native_router.get("/authorize")
async def native_authorize(
    request: Request,
    code_challenge: str,
    code_challenge_method: str,
    redirect_uri: str,
    state: str,
    provider: str | None = None,
) -> RedirectResponse:
    if (
        code_challenge_method != "S256"
        or re.fullmatch(r"[A-Za-z0-9_-]{43}", code_challenge) is None
        or re.fullmatch(r"[A-Za-z0-9_-]{32,128}", state) is None
        or not _native_redirect_uri(redirect_uri)
        or provider not in (None, "google")
    ):
        raise HTTPException(status_code=400, detail="invalid_native_authorization_request")
    ctx = _request_ctx(request)
    db = SessionLocal()
    try:
        try:
            google_url, cookie = oauth_service.build_authorize_url(
                db,
                user_agent=ctx["ua"],
                accept_language=ctx["accept_language"],
                ip_address=ctx["ip"],
                request_id=ctx["request_id"],
                native_context={
                    "code_challenge": code_challenge,
                    "redirect_uri": redirect_uri,
                    "state": state,
                },
            )
        except oauth_service.OauthConfigError:
            raise HTTPException(status_code=503, detail="oauth_unconfigured") from None
    finally:
        db.close()
    response = RedirectResponse(url=google_url, status_code=302)
    _set_session_cookie(response, cookie)
    return response


@native_router.post("/token")
async def native_token(req: NativeTokenRequest, request: Request) -> dict:
    if re.fullmatch(r"[A-Za-z0-9._~-]{43,128}", req.code_verifier) is None:
        raise HTTPException(status_code=400, detail="invalid_code_verifier")
    ctx = _request_ctx(request)
    db = SessionLocal()
    try:
        try:
            handoff = oauth_service.consume_handoff(
                db,
                handoff_code=req.code,
                browser_session_cookie=None,
                code_verifier=req.code_verifier,
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
        except oauth_service.OauthError:
            raise HTTPException(status_code=400, detail="invalid_grant") from None
        session = sessions.verify(db, handoff["refresh_token"])
        user = db_users.get_by_id(db, handoff["user"]["id"])
        if (
            session is None
            or user is None
            or not user.active
            or user.locked
            or session.user_id != user.id
            or session.org_id != user.org_id
        ):
            raise HTTPException(status_code=401, detail="invalid_session")
        try:
            tenant_id, organization_id, workspace_id = inference_workspace_binding(
                db, user_id=user.id, workspace_id=None
            )
            inference_token, _ = create_inference_access_token(
                user_id=user.id,
                tenant_id=tenant_id,
                organization_id=organization_id,
                workspace_id=workspace_id,
                session_id=session.id,
            )
        except ValueError:
            raise HTTPException(status_code=503, detail="inference_auth_unconfigured") from None
        return {
            "access_token": handoff["access_token"],
            "refresh_token": handoff["refresh_token"],
            "inference_access_token": inference_token,
            "expires_at": int(time.time()) + ACCESS_TOKEN_TTL_MINUTES * 60,
            "provider": "google",
            "user_id": user.id,
            "workspace_id": workspace_id,
        }
    finally:
        db.close()


@native_router.post("/refresh")
async def native_refresh(req: NativeRefreshRequest, request: Request) -> dict:
    if req.provider not in (None, "google"):
        raise HTTPException(status_code=400, detail="invalid_provider")
    db = SessionLocal()
    try:
        session = sessions.verify(db, req.refresh_token)
        if session is None:
            raise HTTPException(status_code=401, detail="invalid_refresh_token")
        user = db_users.get_by_id(db, session.user_id)
        if user is None or not user.active or user.locked or user.org_id != session.org_id:
            raise HTTPException(status_code=401, detail="user_inactive")
        _, _, workspace_id = inference_workspace_binding(db, user_id=user.id, workspace_id=None)
        user_id = user.id
    finally:
        db.close()
    rotated = await account_refresh(
        RefreshRequest(refresh_token=req.refresh_token, workspace_id=workspace_id), request
    )
    if rotated.inference_access_token is None:
        raise HTTPException(status_code=503, detail="inference_auth_unconfigured")
    return {
        "access_token": rotated.access_token,
        "refresh_token": rotated.refresh_token,
        "inference_access_token": rotated.inference_access_token,
        "expires_at": int(time.time()) + rotated.expires_in,
        "provider": "google",
        "user_id": user_id,
        "workspace_id": workspace_id,
    }


__all__ = ["native_router", "router"]
