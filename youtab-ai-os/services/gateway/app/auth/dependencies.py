"""JWT bearer auth that validates against the DB user row (Phase 5.0).

The access token is stateless (no DB hit) and lets us decode identity
from the JWT alone. ``get_current_user`` then does ONE indexed DB read
to confirm the user is still active and not locked — this is the
"revoke fast" property: if an admin deactivates a user, the very next
API call rejects regardless of the still-valid JWT.

RBAC helpers
------------
- ``require_role(role)`` — exact role match.
- ``require_any_role(*roles)`` — one of N.
- ``require_super_admin()`` / ``require_tenant_admin()`` — common cases.

All denials use plain HTTP 401/403 with stable ``detail`` codes for the
UI to localise.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256

from app.auth import db_users, sessions
from app.auth.register_service import personal_tenant_id
from app.auth.tokens import decode_access_token, decode_inference_access_token
from app.db.apikey_models import APIKey
from app.db.database import SessionLocal
from app.db.org_models import Organization
from app.db.user_models import (
    ROLE_OPERATOR,
    ROLE_SUPER_ADMIN,
    ROLE_SUPPORT,
    ROLE_TENANT_ADMIN,
    ROLE_VIEWER,
    User,
)
from app.office.authorization import WorkspacePolicySnapshot, resolve_workspace_scope
from app.office.errors import WorkspaceAccessDeniedError
from app.office.models import WorkspaceRecord
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWTError as JWTError
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

_security = HTTPBearer(auto_error=True)
_inference_security = HTTPBearer(auto_error=False)


def inference_workspace_binding(
    db: Session, *, user_id: str, workspace_id: str | None
) -> tuple[str, str | None, str]:
    """Check membership; None selects the Authority's unique private workspace."""
    empty_policy = WorkspacePolicySnapshot(
        tenant_policy=frozenset(),
        workspace_policy=frozenset(),
        entitlement=frozenset(),
    )
    try:
        scope = resolve_workspace_scope(
            db,
            principal_user_id=user_id,
            workspace_locator=workspace_id,
            policy=empty_policy,
        )
    except (WorkspaceAccessDeniedError, ValidationError):
        raise HTTPException(status_code=403, detail="inference_workspace_denied") from None
    workspace = db.get(WorkspaceRecord, scope.workspace_id)
    if workspace is None:
        raise HTTPException(status_code=403, detail="inference_workspace_denied")
    return scope.tenant_id, workspace.organization_id, scope.workspace_id


def get_inference_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_inference_security),
) -> dict[str, str | None]:
    """Require a dedicated inference token and database-fresh authority.

    Account JWTs, API keys, and hosted Runtime credentials have no path through
    this dependency.  It is the verifier for inference-resource routes only.
    """
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="inference_token_required")
    try:
        claims = decode_inference_access_token(credentials.credentials)
    except JWTError:
        raise HTTPException(status_code=401, detail="invalid_inference_token") from None
    except ValueError:
        raise HTTPException(status_code=503, detail="inference_auth_unconfigured") from None

    return current_inference_principal(
        user_id=claims["sub"], tenant_id=claims["tenant_id"], session_id=claims["sid"],
        workspace_id=claims["workspace_id"], organization_id=claims["organization_id"],
    )


def current_inference_principal(
    *, user_id: str, tenant_id: str, session_id: str, workspace_id: str, organization_id: str | None,
) -> dict[str, str | None]:
    """Recheck a previously authenticated binding without retaining bearer tokens."""
    db = SessionLocal()
    try:
        user = db_users.get_by_id(db, user_id)
        if user is None or not user.active or user.locked or user.org_id != tenant_id:
            raise HTTPException(status_code=401, detail="inference_principal_inactive")
        session = sessions.active_by_id(db, session_id)
        if session is None or session.user_id != user.id or session.org_id != user.org_id:
            raise HTTPException(status_code=401, detail="inference_session_inactive")
        try:
            binding = inference_workspace_binding(
                db, user_id=user.id, workspace_id=workspace_id
            )
        except HTTPException:
            raise HTTPException(status_code=403, detail="inference_workspace_denied") from None
        if binding != (tenant_id, organization_id, workspace_id):
            raise HTTPException(status_code=403, detail="inference_workspace_denied")
        return {
            "user_id": user.id,
            "tenant_id": tenant_id,
            "organization_id": organization_id,
            "workspace_id": workspace_id,
            "session_id": session.id,
        }
    finally:
        db.close()


def customer_key_principal(db: Session, key: APIKey | None) -> dict[str, str | None]:
    """Resolve the current key, owner and workspace in the caller's transaction."""
    expiry = key.expires_at if key is not None else None
    if (
        key is None or not key.active or key.key_kind != "simorgh_customer"
        or key.scopes != "simorgh:invoke" or expiry is None
        or expiry.replace(tzinfo=expiry.tzinfo or UTC) <= datetime.now(UTC)
        or not key.workspace_id
    ):
        raise HTTPException(status_code=401, detail="invalid_simorgh_key")
    user = db_users.get_by_id(db, key.user_id)
    organization = db.get(Organization, key.org_id)
    if (user is None or not user.active or user.locked or user.org_id != key.org_id
            or (organization is not None and not organization.active)):
        raise HTTPException(status_code=401, detail="simorgh_key_owner_inactive")
    tenant_id, organization_id, workspace_id = inference_workspace_binding(
        db, user_id=user.id, workspace_id=key.workspace_id,
    )
    if (tenant_id != key.org_id or workspace_id != key.workspace_id
            or (organization_id is None) != (key.org_id == personal_tenant_id(user.id))):
        raise HTTPException(status_code=403, detail="inference_workspace_denied")
    if organization_id is not None and (organization is None or user.role != ROLE_TENANT_ADMIN):
        raise HTTPException(status_code=403, detail="simorgh_organization_key_unavailable")
    return {
        "user_id": user.id, "tenant_id": tenant_id, "organization_id": organization_id,
        "workspace_id": workspace_id, "session_id": None,
        "customer_key_id": key.id, "retail_billing_account_id": key.org_id,
    }


def require_current_customer_key(db: Session, principal: dict[str, str | None]) -> None:
    """Refuse a revoked or rebound key before a retail hold or earned charge."""
    key_id = principal.get("customer_key_id")
    if not key_id or customer_key_principal(
        db, db.scalar(select(APIKey).where(APIKey.id == key_id).with_for_update())
    ) != principal:
        raise HTTPException(status_code=401, detail="invalid_simorgh_key")


def get_simorgh_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_inference_security),
) -> dict[str, str | None]:
    """Use a fresh, workspace-bound customer key only on the named Simorgh wire."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="inference_token_required")
    raw = credentials.credentials
    if not raw.startswith("YTB_"):
        return get_inference_principal(credentials)
    if len(raw) != 68 or any(c not in "0123456789abcdef" for c in raw[4:]):
        raise HTTPException(status_code=401, detail="invalid_simorgh_key")

    with SessionLocal() as db:
        key = db.scalar(select(APIKey).where(APIKey.hashed_key == sha256(raw.encode()).hexdigest()))
        return customer_key_principal(db, key)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_security),
    request: Request = None,
) -> dict:
    """Decode the JWT, confirm the user is still active + unlocked.

    Returns a plain dict (the access token claims plus a freshness check).
    Routes that need the full ORM row use ``get_current_user_row``.
    """
    managed = None
    try:
        payload = decode_access_token(credentials.credentials)
    except (JWTError, ValueError):
        route = request.scope.get("route") if request is not None else None
        if (route is None or request.method != "POST"
                or getattr(route, "path", None) != "/v1/youtab_chat/threads/{thread_id}/messages"):
            raise HTTPException(status_code=401, detail="invalid_or_expired_token") from None
        from app.auth.tokens import decode_managed_read_token

        try:
            managed = payload = decode_managed_read_token(credentials.credentials)
        except (JWTError, ValueError):
            raise HTTPException(status_code=401, detail="invalid_or_expired_token") from None
        if request.path_params.get("thread_id") != managed.get("thread_id"):
            raise HTTPException(status_code=403, detail="managed_thread_mismatch")

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="invalid_token_payload")

    db = SessionLocal()
    try:
        user = db_users.get_by_id(db, user_id)
        if user is None or not user.active:
            raise HTTPException(status_code=401, detail="user_inactive")
        if user.locked:
            raise HTTPException(status_code=403, detail="user_locked")
        if managed is not None:
            require_active_account_session(db, user={
                "session_id": managed["sid"], "user_id": user.id, "tenant_id": user.org_id,
            })
            if user.org_id != managed.get("tenant_id"):
                raise HTTPException(status_code=403, detail="managed_tenant_mismatch")
        return {
            **({"managed_read": managed} if managed is not None else {}),
            "user_id": user.id,
            "username": user.username,
            "role": user.role,
            "tenant_id": user.org_id,
            "session_id": payload.get("sid"),
            "must_change_password": bool(user.must_change_password),
            "mfa_enabled": bool(user.mfa_enabled),
            # Explicit profile language preference (BCP 47) or None when the
            # user never chose. None is meaningful: it is the difference
            # between "wants English" and "has not said", and only the former
            # may outrank what the user actually writes.
            "language": user.language,
        }
    finally:
        db.close()


def get_current_user_row(
    credentials: HTTPAuthorizationCredentials = Depends(_security),
) -> User:
    """Variant that returns the full ``User`` ORM row.

    Use this when the route needs to mutate the user (e.g. change-password,
    update profile). Caller is responsible for closing the session — for
    most uses, the standard ``SessionLocal()`` context inside the route
    body is the pattern.
    """
    try:
        payload = decode_access_token(credentials.credentials)
    except (JWTError, ValueError):
        raise HTTPException(status_code=401, detail="invalid_or_expired_token") from None
    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="invalid_token_payload")
    db = SessionLocal()
    try:
        user = db_users.get_by_id(db, user_id)
        if user is None or not user.active:
            raise HTTPException(status_code=401, detail="user_inactive")
        if user.locked:
            raise HTTPException(status_code=403, detail="user_locked")
        return user
    finally:
        db.close()


def require_active_account_session(db: Session, *, user: dict) -> str:
    """Bind an account JWT to its current, matching device session for privileged reads."""

    session_id = user.get("session_id")
    session = sessions.active_by_id(db, session_id) if isinstance(session_id, str) else None
    if (
        session is None
        or session.user_id != user.get("user_id")
        or session.org_id != user.get("tenant_id")
    ):
        raise HTTPException(status_code=401, detail="account_session_inactive")
    return session.id


# ---------------------------------------------------------------------------
# RBAC helpers
# ---------------------------------------------------------------------------


def require_role(required_role: str) -> Callable:
    """Exact-match role guard."""

    def checker(user: dict = Depends(get_current_user)) -> dict:
        if user.get("role") != required_role:
            raise HTTPException(status_code=403, detail="insufficient_permissions")
        return user

    return checker


def require_any_role(*roles: str) -> Callable:
    """Allow if the user has any of the given roles."""
    allowed = set(roles)

    def checker(user: dict = Depends(get_current_user)) -> dict:
        if user.get("role") not in allowed:
            raise HTTPException(status_code=403, detail="insufficient_permissions")
        return user

    return checker


def require_super_admin() -> Callable:
    return require_role(ROLE_SUPER_ADMIN)


def require_tenant_admin_or_above() -> Callable:
    """Either tenant_admin (their tenant) or super_admin (all tenants)."""
    return require_any_role(ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN)


def require_operator_or_above() -> Callable:
    """Standard authenticated user — operator, tenant_admin, super_admin.

    Note: support is intentionally NOT included here — support handles
    customer-facing tasks and should not be reachable by an "operator
    tier" role check. Routes that legitimately want both must call
    :func:`require_support_or_above` instead.
    """
    return require_any_role(ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN, ROLE_OPERATOR)


def require_support_or_above() -> Callable:
    """Support-tier and up — support, operator, tenant_admin, super_admin.

    Phase B.3.c-support-role. Use on customer-help routes (view an
    account, resend a verification email) that support should be able
    to serve. Anything mutating state beyond that should be gated by
    :func:`require_permission` too.
    """
    return require_any_role(ROLE_SUPER_ADMIN, ROLE_TENANT_ADMIN, ROLE_OPERATOR, ROLE_SUPPORT)


# ---------------------------------------------------------------------------
# Phase B.3.c.1 — fine-grained capability gate (permissions catalog)
# ---------------------------------------------------------------------------


def require_permission(required_perm: str) -> Callable:
    """Return a FastAPI dep that enforces ``required_perm`` is granted.

    Rules:

    * ``super_admin`` bypasses this check (they can do everything by
      role identity; deliberate — bootstrap accounts and legacy rows
      keep working without a permissions backfill).
    * Every other caller must have ``required_perm`` in their user
      row's ``permissions`` JSON list. The list is loaded via a full
      ``User`` row lookup (identical to the row used by other perm-
      sensitive routes) so a stale JWT payload does not grant access
      that has since been revoked in the database.
    * Missing = HTTP 403 with ``detail={"code": "insufficient_permissions",
      "required_permission": <perm>}`` so the frontend can show the
      exact missing capability.

    Composes cleanly with :func:`require_role`, :func:`require_step_up`
    and the tenant guard — each dep runs independently and any one 403
    short-circuits the request. The intended chain on destructive
    routes is:

        role_check  (identity)   AND
        require_permission(perm) (capability) AND
        require_step_up(scope)   (fresh verification)
    """

    def checker(user: User = Depends(get_current_user_row)) -> User:
        # super_admin bypass — role identity implies all capabilities.
        if user.role == ROLE_SUPER_ADMIN:
            return user
        # Permissions column may be NULL on legacy rows (pre-0039); treat
        # as empty list for a strict deny-by-default posture.
        granted = user.permissions or []
        if required_perm not in granted:
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "insufficient_permissions",
                    "required_permission": required_perm,
                    "message": (
                        f"This action requires the '{required_perm}' "
                        "permission. Ask a super_admin to grant it."
                    ),
                },
            )
        return user

    return checker


# Re-export role constants so callers don't need to know the layout.
__all__ = [
    "ROLE_OPERATOR",
    "ROLE_SUPER_ADMIN",
    "ROLE_SUPPORT",
    "ROLE_TENANT_ADMIN",
    "ROLE_VIEWER",
    "get_current_user",
    "get_current_user_row",
    "require_any_role",
    "require_operator_or_above",
    "require_permission",
    "require_role",
    "require_super_admin",
    "require_support_or_above",
    "require_tenant_admin_or_above",
]
