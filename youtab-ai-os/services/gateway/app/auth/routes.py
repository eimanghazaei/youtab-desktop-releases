"""Production auth routes (Phase 5.0).

Endpoints:
- ``POST /v1/auth/login``            — username + password, returns access + refresh.
- ``POST /v1/auth/refresh``          — rotate refresh, mint new access.
- ``POST /v1/auth/logout``           — revoke one session.
- ``POST /v1/auth/logout-all``       — revoke every session for the user.
- ``POST /v1/auth/deactivate-me``    — self-service soft-delete (password re-auth).
- ``POST /v1/auth/change-password``  — authenticated password change.
- ``GET  /v1/auth/me``               — current user info.
- ``GET  /v1/auth/password-policy``  — what the UI should enforce on the form.

OWASP-aligned behaviour:
- Generic ``invalid_credentials`` error — no username enumeration.
- Lockout after N failed attempts (OWASP A07).
- Refresh-token rotation on every refresh (mitigates token theft).
- Every event audit-logged.
"""

from __future__ import annotations

from app.auth import audit, db_users, lockout, sessions
from app.auth.dependencies import (
    get_current_user,
    get_current_user_row,
    inference_workspace_binding,
)
from app.auth.passwords import (
    policy_summary,
    verify_password,
)
from app.auth.schemas import (
    ChangePasswordRequest,
    DeactivateMeRequest,
    LoginRequest,
    LoginResponse,
    LogoutRequest,
    MeResponse,
    RefreshRequest,
    RefreshResponse,
)
from app.auth.tokens import (
    ACCESS_TOKEN_TTL_MINUTES,
    create_access_token,
    create_inference_access_token,
    inference_resource_identifiers,
)
from app.db.database import SessionLocal
from app.db.user_models import ROLE_SUPER_ADMIN
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

router = APIRouter()


def _request_ctx(request: Request) -> dict[str, str | None]:
    return {
        "ip": (request.client.host if request.client else None),
        "ua": request.headers.get("user-agent"),
        "request_id": request.headers.get("x-request-id"),
    }


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------


@router.post("/login", response_model=LoginResponse)
async def login(req: LoginRequest, request: Request) -> LoginResponse:
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        user = db_users.find_by_username(db, username=req.username, tenant_id=req.tenant_id)

        # Generic 401 — no username enumeration. We still record the
        # failure (with the attempted handle in payload) so the audit
        # log can show "lots of bad attempts targeting alice" later.
        if user is None or not user.active:
            audit.record(
                db,
                kind="login_failure",
                org_id=req.tenant_id or "_unknown",
                user_id=None,
                payload={"reason": "no_such_user", "attempted_username": req.username[:64]},
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
            raise HTTPException(status_code=401, detail="invalid_credentials")

        if lockout.is_currently_locked(user):
            audit.record(
                db,
                kind="login_failure",
                org_id=user.org_id,
                user_id=user.id,
                payload={"reason": "locked", "locked_reason": user.locked_reason},
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
            raise HTTPException(status_code=423, detail="account_locked")

        if not verify_password(req.password, user.hashed_password):
            tripped = lockout.register_failure(db, user)
            db.commit()
            audit.record(
                db,
                kind="login_failure",
                org_id=user.org_id,
                user_id=user.id,
                payload={
                    "reason": "bad_password",
                    "failed_count": user.failed_login_count,
                    "locked_this_request": tripped,
                },
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
            if tripped:
                audit.record(
                    db,
                    kind="account_locked",
                    org_id=user.org_id,
                    user_id=user.id,
                    payload={"reason": "too_many_failed_logins"},
                    ip_address=ctx["ip"],
                    user_agent=ctx["ua"],
                    request_id=ctx["request_id"],
                )
            raise HTTPException(status_code=401, detail="invalid_credentials")

        # ---- credentials verified --------------------------------------
        db_users.update_login_telemetry(db, user=user, ip_address=ctx["ip"], user_agent=ctx["ua"])
        db_users.maybe_rehash(db, user, req.password)

        # Issue access + refresh.
        refresh_raw, session_row = sessions.issue(
            db,
            user_id=user.id,
            org_id=user.org_id,
            ip_address=ctx["ip"],
            user_agent=ctx["ua"],
        )
        access_token, _ = create_access_token(
            user_id=user.id,
            username=user.username,
            role=user.role,
            tenant_id=user.org_id,
            session_id=session_row.id,
        )

        audit.record(
            db,
            kind="login_success",
            org_id=user.org_id,
            user_id=user.id,
            payload={"role": user.role, "must_change_password": bool(user.must_change_password)},
            ip_address=ctx["ip"],
            user_agent=ctx["ua"],
            request_id=ctx["request_id"],
        )

        return LoginResponse(
            access_token=access_token,
            refresh_token=refresh_raw,
            expires_in=ACCESS_TOKEN_TTL_MINUTES * 60,
            role=user.role,
            user_id=user.id,
            username=user.username,
            tenant_id=user.org_id,
            must_change_password=bool(user.must_change_password),
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Refresh (rotates the token)
# ---------------------------------------------------------------------------


@router.post("/refresh", response_model=RefreshResponse, response_model_exclude_none=True)
async def refresh(req: RefreshRequest, request: Request) -> RefreshResponse:
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        session_row = sessions.verify(db, req.refresh_token)
        if session_row is None:
            audit.record(
                db,
                kind="refresh_failure",
                org_id="_unknown",
                payload={"reason": "invalid_or_revoked"},
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
            raise HTTPException(status_code=401, detail="invalid_refresh_token")

        user = db_users.get_by_id(db, session_row.user_id)
        if user is None or not user.active or user.locked or user.org_id != session_row.org_id:
            sessions.revoke(db, session_row, reason="user_inactive_or_locked")
            audit.record(
                db,
                kind="refresh_failure",
                org_id=session_row.org_id,
                user_id=session_row.user_id,
                payload={"reason": "user_inactive_or_locked"},
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
            raise HTTPException(status_code=401, detail="user_inactive")

        organization_id: str | None = None
        workspace_id: str | None = None
        if req.workspace_id is not None:
            try:
                inference_resource_identifiers()
            except ValueError:
                raise HTTPException(status_code=503, detail="inference_auth_unconfigured") from None
            _, organization_id, workspace_id = inference_workspace_binding(
                db, user_id=user.id, workspace_id=req.workspace_id
            )

        new_raw, new_row = sessions.rotate(
            db, session_row, ip_address=ctx["ip"], user_agent=ctx["ua"]
        )
        sessions.touch(db, new_row)

        access_token, _ = create_access_token(
            user_id=user.id,
            username=user.username,
            role=user.role,
            tenant_id=user.org_id,
            session_id=new_row.id,
        )
        inference_access_token = None
        if workspace_id is not None:
            inference_access_token, _ = create_inference_access_token(
                user_id=user.id,
                tenant_id=user.org_id,
                organization_id=organization_id,
                workspace_id=workspace_id,
                session_id=new_row.id,
            )
        audit.record(
            db,
            kind="refresh_success",
            org_id=user.org_id,
            user_id=user.id,
            ip_address=ctx["ip"],
            user_agent=ctx["ua"],
            request_id=ctx["request_id"],
        )
        return RefreshResponse(
            access_token=access_token,
            refresh_token=new_raw,
            expires_in=ACCESS_TOKEN_TTL_MINUTES * 60,
            inference_access_token=inference_access_token,
            inference_expires_in=(
                ACCESS_TOKEN_TTL_MINUTES * 60 if inference_access_token is not None else None
            ),
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Logout (one session) + logout-all (every session)
# ---------------------------------------------------------------------------


@router.post("/logout")
async def logout(req: LogoutRequest, request: Request) -> dict:
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        session_row = sessions.verify(db, req.refresh_token)
        if session_row is not None:
            sessions.revoke(db, session_row, reason="user_logout")
            audit.record(
                db,
                kind="logout",
                org_id=session_row.org_id,
                user_id=session_row.user_id,
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
        # Idempotent — unknown token also returns 204-equivalent.
        return {"ok": True}
    finally:
        db.close()


@router.post("/logout-all")
async def logout_all(request: Request, current=Depends(get_current_user)) -> dict:
    """Revoke EVERY session for the current user (kill all devices)."""
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        n = sessions.revoke_all_for_user(db, user_id=current["user_id"], reason="all_sessions")
        audit.record(
            db,
            kind="all_sessions_revoked",
            org_id=current["tenant_id"],
            user_id=current["user_id"],
            actor_user_id=current["user_id"],
            payload={"sessions_revoked": n},
            ip_address=ctx["ip"],
            user_agent=ctx["ua"],
            request_id=ctx["request_id"],
        )
        return {"ok": True, "sessions_revoked": n}
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Self-service account deactivation (soft-delete)
# ---------------------------------------------------------------------------


@router.post("/deactivate-me")
async def deactivate_me(
    req: DeactivateMeRequest,
    request: Request,
    current=Depends(get_current_user_row),
) -> dict:
    """Self-service soft-delete: the signed-in user deactivates their own
    account and every one of their sessions is revoked.

    Why soft, not hard: this mirrors the admin ``DELETE /v1/admin/users/{id}``
    path (``db_users.deactivate_user``) so an accidental or coerced deletion
    is recoverable by an admin via ``POST .../reactivate`` — no user data is
    destroyed here. The Owner chose this behaviour over irreversible erasure.

    Security (OWASP):
    * A01 Broken Access Control — authenticated to the caller's OWN row only
      (``get_current_user_row``); there is no ``user_id`` parameter, so it
      can never act on another account.
    * A07 Identification & Authentication Failures — re-authenticates with the
      current password before the destructive effect, so a hijacked or
      walk-up access token cannot deactivate a password account on its own.
      Wrong password returns the same generic ``invalid_credentials`` as login
      AND registers a lockout failure, so this endpoint cannot become an
      unlimited password-guessing oracle for a stolen access token — it
      honours the very same lockout the login path does.
    * A09 Logging — every attempt, denial and success is audit-logged.

    Password re-auth is mandatory for EVERY account, with no OAuth bypass. An
    earlier revision skipped the password when the account had an active OAuth
    link, to let OAuth-only users (who have no usable password) delete — but a
    password user who has ALSO linked a provider keeps their real password hash,
    so that bypass let a stolen access token deactivate a password-capable
    account with any wrong password. There is no stored signal that reliably
    separates "OAuth-only, no usable password" from "has a password AND a linked
    provider", so the safe choice is to require the password for all. This costs
    nothing in practice: the delete UI always collects a password, so an
    OAuth-only user could not complete the flow through it regardless.
    (Follow-up: a detectable unusable-password marker set at OAuth signup, plus
    an OAuth-aware confirmation, would let OAuth-only accounts self-delete
    without weakening password accounts.)

    The Owner (``super_admin``) account is refused here on purpose: it is the
    only principal that can administer the platform, and letting it revoke its
    own last session would be an irreversible self-lockout. Owners who must
    step down do so through an explicit admin action, not this self-service
    route.
    """
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        # Re-fetch inside this session so we can mutate and read the hash.
        user = db_users.get_by_id(db, current.id)
        if user is None:
            raise HTTPException(status_code=401, detail="user_not_found")
        if user.role == ROLE_SUPER_ADMIN:
            audit.record(
                db,
                kind="self_deactivation_denied",
                org_id=user.org_id,
                user_id=user.id,
                actor_user_id=user.id,
                payload={"reason": "owner_account"},
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
            raise HTTPException(status_code=403, detail="owner_cannot_self_deactivate")
        # A stolen access token must not become an unlimited password-guessing
        # oracle: honour any active lockout before touching the password, and
        # count failures against the same threshold the login path uses.
        if lockout.is_currently_locked(user):
            audit.record(
                db,
                kind="self_deactivation_denied",
                org_id=user.org_id,
                user_id=user.id,
                actor_user_id=user.id,
                payload={"reason": "locked"},
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
            raise HTTPException(status_code=423, detail="account_locked")
        # The password must verify for every account — no bypass. A wrong
        # password is refused and charged a lockout failure so a stolen access
        # token cannot brute-force its way to a deactivation.
        if not verify_password(req.password, user.hashed_password):
            tripped = lockout.register_failure(db, user)
            db.commit()
            audit.record(
                db,
                kind="self_deactivation_denied",
                org_id=user.org_id,
                user_id=user.id,
                actor_user_id=user.id,
                payload={
                    "reason": "password_wrong",
                    "failed_count": user.failed_login_count,
                    "locked_this_request": tripped,
                },
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
            if tripped:
                audit.record(
                    db,
                    kind="account_locked",
                    org_id=user.org_id,
                    user_id=user.id,
                    actor_user_id=user.id,
                    payload={"reason": "too_many_failed_logins"},
                    ip_address=ctx["ip"],
                    user_agent=ctx["ua"],
                    request_id=ctx["request_id"],
                )
            raise HTTPException(status_code=401, detail="invalid_credentials")
        # Soft-delete + revoke every session (the caller's included). The
        # actor IS the subject for self-service — recorded inside the helper.
        db_users.deactivate_user(db, user=user, actor_user_id=user.id, audit_ctx=ctx)
        return {"ok": True}
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Change password
# ---------------------------------------------------------------------------


@router.post("/change-password")
async def change_password(
    req: ChangePasswordRequest,
    request: Request,
    current=Depends(get_current_user_row),
) -> dict:
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        # Re-fetch in this session so we can mutate.
        user = db_users.get_by_id(db, current.id)
        if user is None:
            raise HTTPException(status_code=401, detail="user_not_found")
        if not verify_password(req.current_password, user.hashed_password):
            audit.record(
                db,
                kind="password_change_denied",
                org_id=user.org_id,
                user_id=user.id,
                payload={"reason": "current_password_wrong"},
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
            raise HTTPException(status_code=401, detail="invalid_credentials")
        try:
            db_users.change_password(
                db,
                user=user,
                new_password=req.new_password,
                actor_user_id=user.id,
                audit_ctx=ctx,
            )
        except db_users.PasswordPolicyError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "password_policy_violation",
                    "violations": [{"code": v.code, "message": v.message} for v in exc.violations],
                },
            ) from exc
        return {"ok": True}
    finally:
        db.close()


# ---------------------------------------------------------------------------
# /me + password-policy
# ---------------------------------------------------------------------------


@router.get("/me", response_model=MeResponse)
async def me(current=Depends(get_current_user_row)) -> MeResponse:
    return MeResponse(
        user_id=current.id,
        username=current.username,
        email=current.email,
        full_name=current.full_name,
        role=current.role,
        tenant_id=current.org_id,
        must_change_password=bool(current.must_change_password),
        mfa_enabled=bool(current.mfa_enabled),
        last_login_at=current.last_login_at.isoformat() if current.last_login_at else None,
    )


@router.get("/password-policy")
async def get_password_policy() -> dict:
    """Public — UIs render the live policy in the password-change form."""
    return policy_summary()
