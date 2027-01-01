"""Admin user management (Phase 5.0).

CRUD on the ``users`` table for super_admin (any tenant) and
tenant_admin (their own tenant). Each operation is audit-logged.

Endpoints (prefix ``/v1/admin/users``):
- ``POST   /``                       Create a user.
- ``GET    /``                       List users (current tenant for tenant_admin,
                                     all tenants for super_admin via ?tenant_id=).
- ``GET    /{user_id}``              Read one.
- ``PATCH  /{user_id}``              Update full_name / role / active.
- ``DELETE /{user_id}``              Soft-delete (deactivate).
- ``POST   /{user_id}/reactivate``   Restore a previously-deactivated user.
- ``POST   /{user_id}/unlock``       Clear lockout state.
- ``POST   /{user_id}/revoke-sessions`` Force logout from every device.
- ``POST   /{user_id}/reset-password``  Admin sets a new temporary password.

Tenant scoping
--------------
- super_admin can act on any tenant; ``?tenant_id=`` lets them target a
  specific one when creating users.
- tenant_admin is restricted to their own tenant. Attempts to read /
  mutate users in other tenants return 404 (not 403 — denies
  cross-tenant existence enumeration).
"""

from __future__ import annotations

# Phase 5.F.1.4.c Commit 3b — webauthn_policy is a HIGH-RISK security
# control. PATCH of this field requires BOTH require_super_admin() and
# a fresh step-up grant for scope 'webauthn_policy_change'. The §5 #9
# invariant (≥2 active credentials when flipping to 'webauthn_required')
# is re-checked under SELECT ... FOR UPDATE in the SAME transaction as
# the policy write. See app/admin/users_routes.py:update() for the
# enforcement path and docs/ops/WEBAUTHN_DEPLOYMENT_NOTES.md for the
# operator workflow.
from app.admin.safety_controls import audit_kinds as _wa_audit_kinds
from app.auth import audit, db_users, lockout, sessions
from app.auth.dependencies import (
    ROLE_SUPER_ADMIN,
    ROLE_TENANT_ADMIN,
    require_permission,
    require_tenant_admin_or_above,
)
from app.auth.mfa_service import has_valid_step_up as _wa_has_valid_step_up
from app.auth.permissions_catalog import (
    PERM_USERS_CREATE,
    PERM_USERS_DELETE,
    PERM_USERS_MANAGE_SESSIONS,
    PERM_USERS_READ,
    PERM_USERS_RESET_PASSWORD,
    PERM_USERS_UNLOCK,
    PERM_USERS_UPDATE,
    UnknownPermissionError,
)
from app.auth.permissions_catalog import (
    validate_permissions as _catalog_validate_permissions,
)
from app.auth.schemas import (
    AdminCreateUserRequest,
    AdminUpdateUserRequest,
    AdminUserOut,
)
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_ADMIN_WRITE
from app.auth.webauthn_service import (
    count_active_credentials_for_update as _wa_count_for_update,
)
from app.db.database import SessionLocal
from app.db.user_models import (
    VALID_ROLES,
    User,
)
from app.db.webauthn_models import POLICY_REQUIRED as _WA_POLICY_REQUIRED
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/admin/users", tags=["admin-users"])


def _request_ctx(request: Request) -> dict:
    return {
        "ip": (request.client.host if request.client else None),
        "ua": request.headers.get("user-agent"),
        "request_id": request.headers.get("x-request-id"),
    }


def _serialise(row: User) -> AdminUserOut:
    return AdminUserOut(
        user_id=row.id,
        tenant_id=row.org_id,
        username=row.username,
        email=row.email,
        full_name=row.full_name,
        role=row.role,
        # Phase B.3.c.1 — expose granted capabilities so the admin
        # panel can render checkboxes pre-ticked on the edit view.
        permissions=list(row.permissions or []),
        active=bool(row.active),
        locked=bool(row.locked),
        mfa_enabled=bool(row.mfa_enabled),
        must_change_password=bool(row.must_change_password),
        last_login_at=row.last_login_at.isoformat() if row.last_login_at else None,
        created_at=row.created_at.isoformat() if row.created_at else None,
    )


def _tenant_guard(actor: dict, target_tenant_id: str) -> None:
    """Block cross-tenant access for non-super-admins.

    Returns 404 rather than 403 so the API doesn't confirm whether the
    target tenant exists when the caller has no rights to see it.
    """
    if actor["role"] == ROLE_SUPER_ADMIN:
        return
    if actor["tenant_id"] != target_tenant_id:
        raise HTTPException(status_code=404, detail="user_not_found")


def _check_role_grant(actor: dict, new_role: str) -> None:
    """Guard against privilege escalation via /v1/admin/users/.

    Phase B.3.c.3-security-fix (OWASP A01):

    * Nobody — not even another super_admin — may create or promote to
      ``super_admin`` (Owner) through this endpoint. Owner accounts are
      seeded via the bootstrap CLI in ``app.auth.bootstrap`` or added
      directly to the database by the platform operator, so there is
      always an out-of-band audit trail. If we allowed super_admin to
      spawn super_admin over HTTP, a compromised owner session would be
      one API call away from planting a permanent shadow owner that
      survives password rotation.
    * Only ``tenant_admin`` and ``operator`` may be created through the
      admin panel. ``viewer`` is the end-user role, added via the
      signup flow — creating one here would be misleading.
    * Anyone caller (super_admin or tenant_admin) can create these two,
      subject to the require_permission(users:create) + step-up gates
      that already sit on the route.
    """
    if new_role not in VALID_ROLES:
        raise HTTPException(status_code=400, detail="invalid_role")
    if new_role == ROLE_SUPER_ADMIN:
        raise HTTPException(
            status_code=403,
            detail={
                "code": "super_admin_creation_forbidden",
                "message": (
                    "Owner (super_admin) accounts cannot be created via "
                    "the admin panel. Use the bootstrap CLI or contact "
                    "platform operations for out-of-band seeding."
                ),
            },
        )
    if new_role not in (ROLE_TENANT_ADMIN, "operator", "support"):
        raise HTTPException(
            status_code=400,
            detail={
                "code": "role_not_creatable",
                "message": (
                    f"Role '{new_role}' cannot be created via the admin "
                    "panel. Only 'tenant_admin', 'operator', and "
                    "'support' are allowed here."
                ),
            },
        )


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------


@router.post(
    "/",
    response_model=AdminUserOut,
    # Phase B.3.b + B.3.c.1 — Add-admin is a destructive action.
    # Two extra gates on top of require_tenant_admin_or_above() (identity):
    #   1. require_permission(users:create) — capability gate; super_admin
    #      bypasses. Anyone else must have 'users:create' in their
    #      permissions JSON list.
    #   2. require_step_up(admin_write)      — fresh MFA proof of presence
    #      via the OTP flow; token in the X-Step-Up-Token header.
    dependencies=[
        Depends(require_permission(PERM_USERS_CREATE)),
        Depends(require_step_up(SCOPE_ADMIN_WRITE)),
    ],
)
async def create(
    req: AdminCreateUserRequest,
    request: Request,
    actor=Depends(require_tenant_admin_or_above()),
) -> AdminUserOut:
    _tenant_guard(actor, req.tenant_id)
    _check_role_grant(actor, req.role)

    db: Session = SessionLocal()
    try:
        try:
            user = db_users.create_user(
                db,
                tenant_id=req.tenant_id,
                username=req.username,
                email=req.email,
                password=req.temporary_password,
                role=req.role,
                full_name=req.full_name,
                must_change_password=True,
                created_by_user_id=actor["user_id"],
                audit_ctx=_request_ctx(request),
                permissions=req.permissions,
            )
        except UnknownPermissionError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "unknown_permissions",
                    "unknown": exc.unknown,
                    "message": str(exc),
                },
            ) from exc
        except db_users.PasswordPolicyError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "password_policy_violation",
                    "violations": [{"code": v.code, "message": v.message} for v in exc.violations],
                },
            ) from exc
        except ValueError as exc:
            code = str(exc)
            if code == "username_taken":
                raise HTTPException(status_code=409, detail="username_taken") from exc
            raise HTTPException(status_code=400, detail=code) from exc
        return _serialise(user)
    finally:
        db.close()


@router.get(
    "/",
    response_model=list[AdminUserOut],
    # Phase B.3.c.1b — read-only route, gated by users:read.
    # super_admin bypasses require_permission automatically.
    dependencies=[Depends(require_permission(PERM_USERS_READ))],
)
async def list_users(
    tenant_id: str | None = Query(default=None),
    include_inactive: bool = Query(default=False),
    actor=Depends(require_tenant_admin_or_above()),
) -> list[AdminUserOut]:
    db: Session = SessionLocal()
    try:
        q = db.query(User)
        if actor["role"] == ROLE_SUPER_ADMIN:
            if tenant_id:
                q = q.filter(User.org_id == tenant_id)
        else:
            # tenant_admin: scoped to their own tenant.
            q = q.filter(User.org_id == actor["tenant_id"])
        if not include_inactive:
            q = q.filter(User.active.is_(True))
        rows = q.order_by(User.username.asc()).all()
        return [_serialise(r) for r in rows]
    finally:
        db.close()


@router.get(
    "/{user_id}",
    response_model=AdminUserOut,
    # Phase B.3.c.1b — read-only route, gated by users:read.
    dependencies=[Depends(require_permission(PERM_USERS_READ))],
)
async def get_one(user_id: str, actor=Depends(require_tenant_admin_or_above())) -> AdminUserOut:
    db: Session = SessionLocal()
    try:
        row = db_users.get_by_id(db, user_id)
        if row is None:
            raise HTTPException(status_code=404, detail="user_not_found")
        _tenant_guard(actor, row.org_id)
        return _serialise(row)
    finally:
        db.close()


@router.patch(
    "/{user_id}",
    response_model=AdminUserOut,
    # Phase B.3.c.1b + 3b-2 — destructive: capability + step-up gate.
    # Note: the inline webauthn_policy_change guard inside update() below
    # requires an ADDITIONAL step-up grant with scope='webauthn_policy_change'
    # for that specific field — the two step-ups compose independently.
    dependencies=[
        Depends(require_permission(PERM_USERS_UPDATE)),
        Depends(require_step_up(SCOPE_ADMIN_WRITE)),
    ],
)
async def update(
    user_id: str,
    req: AdminUpdateUserRequest,
    request: Request,
    actor=Depends(require_tenant_admin_or_above()),
) -> AdminUserOut:
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        row = db_users.get_by_id(db, user_id)
        if row is None:
            raise HTTPException(status_code=404, detail="user_not_found")
        _tenant_guard(actor, row.org_id)

        if req.full_name is not None:
            row.full_name = req.full_name
        if req.role is not None and req.role != row.role:
            _check_role_grant(actor, req.role)
            db_users.change_role(
                db,
                user=row,
                new_role=req.role,
                actor_user_id=actor["user_id"],
                audit_ctx=ctx,
            )
        if req.active is not None and req.active != row.active:
            if req.active:
                db_users.reactivate_user(
                    db, user=row, actor_user_id=actor["user_id"], audit_ctx=ctx
                )
            else:
                # Don't let actor deactivate themselves — protects against
                # admins locking themselves out.
                if row.id == actor["user_id"]:
                    raise HTTPException(status_code=400, detail="cannot_deactivate_self")
                db_users.deactivate_user(
                    db, user=row, actor_user_id=actor["user_id"], audit_ctx=ctx
                )

        # Phase B.3.c-3b-B — fine-grained permissions PATCH.
        # ``None`` means "field omitted, leave existing untouched"; an
        # empty list means "revoke everything". Validation reuses the
        # same catalog as create — unknown entries surface as HTTP 400
        # unknown_permissions to match the create-endpoint contract.
        if req.permissions is not None:
            try:
                perms_normalised = _catalog_validate_permissions(req.permissions)
            except UnknownPermissionError as exc:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "code": "unknown_permissions",
                        "unknown": exc.unknown,
                        "message": str(exc),
                    },
                ) from exc
            before = list(row.permissions or [])
            row.permissions = perms_normalised
            audit.record(
                db,
                kind="user_permissions_updated",
                org_id=row.org_id,
                user_id=row.id,
                actor_user_id=actor["user_id"],
                payload={
                    "before": before,
                    "after": perms_normalised,
                    "added": sorted(set(perms_normalised) - set(before)),
                    "removed": sorted(set(before) - set(perms_normalised)),
                },
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx["request_id"],
            )
        # ===== Phase 5.F.1.4.c Commit 3b — webauthn_policy enforcement =====
        #
        # `webauthn_policy` is NOT a routine profile field. It is a
        # high-risk security control that decides whether the user's
        # account is gated by hardware-token authentication. We gate
        # mutations to it with FOUR independent controls (defence in
        # depth — operator-locked 2026-05-14):
        #
        #   1. RBAC: only super_admin can flip webauthn_policy. This
        #      is stricter than the rest of this PATCH endpoint which
        #      accepts tenant_admin. (OWASP A01 — Broken Access Control.)
        #
        #   2. Step-up: the actor must have a FRESH step-up grant for
        #      scope 'webauthn_policy_change'. This prevents a stolen
        #      JWT from being used to flip policy without recent MFA
        #      re-proof. (OWASP A07 — Identification and Authentication
        #      Failures.)
        #
        #   3. §5 #9 invariant: when target policy is 'webauthn_required',
        #      the TARGET USER must have ≥ 2 active WebAuthn credentials
        #      at the moment of the flip. The count is re-checked under
        #      SELECT ... FOR UPDATE on user_webauthn_credentials in the
        #      SAME transaction as the policy write. This closes the
        #      race window where credential #2 is disabled between the
        #      API pre-check and the policy column write. (OWASP A07
        #      again, plus generic race-condition hardening.)
        #
        #   4. Audit: every successful flip emits WEBAUTHN_POLICY_CHANGED
        #      and every rejection emits WEBAUTHN_POLICY_CHANGE_REJECTED.
        #      Dashboards can detect escalation patterns + rejection
        #      spikes (credential-stealer probing). (OWASP A09 — Security
        #      Logging and Monitoring Failures.)
        #
        # Self-flip rule (operator decision 2026-05-14): a super_admin
        # MAY flip their OWN webauthn_policy under the same four
        # controls. Risk of self-induced lockout is mitigated by the
        # ≥2-credential precondition + the last-credential-disable
        # protection shipped in Commit 2's disable_credential.
        #
        # Downgrade rule (operator decision 2026-05-14): flipping FROM
        # 'webauthn_required' TO 'preferred' or 'optional' does NOT
        # invoke the ≥2-credential check. The check protects against
        # escalation to required, not against existence of required.
        # Future reviewers: do not "helpfully" add a check here on
        # the downgrade path — that would make recovery from a
        # lockout harder, not safer.
        #
        # Idempotent re-set rule: PATCH with the SAME value the user
        # already has still invokes the full validation. Cheap; avoids
        # "did the policy change?" branching complexity.
        if req.webauthn_policy is not None:
            failure_payload_base = {
                "target_user_id": row.id,
                "actor_user_id": actor["user_id"],
                "attempted_policy": req.webauthn_policy,
                "policy_current": getattr(row, "webauthn_policy", None),
            }

            # Gate 1 — RBAC.
            if actor["role"] != ROLE_SUPER_ADMIN:
                audit.record(
                    db,
                    kind=_wa_audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED,
                    org_id=row.org_id,
                    user_id=row.id,
                    actor_user_id=actor["user_id"],
                    payload={
                        **failure_payload_base,
                        "failure_class": "super_admin_required",
                    },
                    ip_address=ctx["ip"],
                    user_agent=ctx["ua"],
                    request_id=ctx.get("request_id"),
                )
                db.commit()  # commit audit before raising
                raise HTTPException(
                    status_code=403,
                    detail={
                        "code": "super_admin_required",
                        "message": ("Flipping webauthn_policy requires the" " super_admin role."),
                    },
                )

            # Gate 2 — fresh step-up grant for the specific scope.
            if not _wa_has_valid_step_up(
                db,
                user_id=actor["user_id"],
                scope="webauthn_policy_change",
            ):
                audit.record(
                    db,
                    kind=_wa_audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED,
                    org_id=row.org_id,
                    user_id=row.id,
                    actor_user_id=actor["user_id"],
                    payload={
                        **failure_payload_base,
                        "failure_class": "step_up_required",
                        "required_scope": "webauthn_policy_change",
                    },
                    ip_address=ctx["ip"],
                    user_agent=ctx["ua"],
                    request_id=ctx.get("request_id"),
                )
                db.commit()
                raise HTTPException(
                    status_code=403,
                    detail={
                        "code": "step_up_required",
                        "scope": "webauthn_policy_change",
                        "message": (
                            "Fresh step-up grant required for scope"
                            " 'webauthn_policy_change'. Obtain one via"
                            " POST /v1/auth/mfa/verify or /v1/auth/webauthn/step-up/finish."
                        ),
                    },
                )

            # Gate 3 — §5 #9 invariant (only when target = required).
            # ALL credential rows for the target user are locked here
            # via SELECT ... FOR UPDATE so a concurrent disable cannot
            # slip in between count and policy write.
            active_credential_count: int | None = None
            if req.webauthn_policy == _WA_POLICY_REQUIRED:
                active_credential_count = _wa_count_for_update(db, row.id)
                # Narrow int|None -> int for mypy; _wa_count_for_update
                # returns an int (COUNT ... FOR UPDATE), never None.
                assert active_credential_count is not None
                if active_credential_count < 2:
                    audit.record(
                        db,
                        kind=_wa_audit_kinds.WEBAUTHN_POLICY_CHANGE_REJECTED,
                        org_id=row.org_id,
                        user_id=row.id,
                        actor_user_id=actor["user_id"],
                        payload={
                            **failure_payload_base,
                            "failure_class": "webauthn_required_needs_two_credentials",
                            "active_credential_count": int(active_credential_count),
                            "minimum_required": 2,
                        },
                        ip_address=ctx["ip"],
                        user_agent=ctx["ua"],
                        request_id=ctx.get("request_id"),
                    )
                    db.commit()
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "code": "webauthn_required_needs_two_credentials",
                            "active_credential_count": int(active_credential_count),
                            "minimum_required": 2,
                            "message": (
                                "Flipping webauthn_policy to 'webauthn_required'"
                                " requires the target user to have at least 2"
                                " active WebAuthn credentials. A single lost or"
                                " damaged hardware key must never create an"
                                " immediate super_admin lockout."
                            ),
                        },
                    )
            # All four gates passed → apply the flip + audit success.
            previous_policy = getattr(row, "webauthn_policy", None)
            row.webauthn_policy = req.webauthn_policy
            audit.record(
                db,
                kind=_wa_audit_kinds.WEBAUTHN_POLICY_CHANGED,
                org_id=row.org_id,
                user_id=row.id,
                actor_user_id=actor["user_id"],
                payload={
                    "target_user_id": row.id,
                    "actor_user_id": actor["user_id"],
                    "previous_policy": previous_policy,
                    "new_policy": req.webauthn_policy,
                    "active_credential_count": (
                        int(active_credential_count)
                        if active_credential_count is not None
                        else None
                    ),
                    "is_self_flip": row.id == actor["user_id"],
                },
                ip_address=ctx["ip"],
                user_agent=ctx["ua"],
                request_id=ctx.get("request_id"),
            )
        # ===== end Phase 5.F.1.4.c Commit 3b enforcement block =====
        db.commit()
        db.refresh(row)
        audit.record(
            db,
            kind="user_updated",
            org_id=row.org_id,
            user_id=row.id,
            actor_user_id=actor["user_id"],
            ip_address=ctx["ip"],
            user_agent=ctx["ua"],
            request_id=ctx["request_id"],
        )
        return _serialise(row)
    finally:
        db.close()


@router.delete(
    "/{user_id}",
    # Phase B.3.c.1b + 3b-2 — destructive: capability + step-up gate.
    dependencies=[
        Depends(require_permission(PERM_USERS_DELETE)),
        Depends(require_step_up(SCOPE_ADMIN_WRITE)),
    ],
)
async def deactivate(
    user_id: str,
    request: Request,
    actor=Depends(require_tenant_admin_or_above()),
) -> dict:
    """Soft-delete. Revokes all sessions. ``POST .../reactivate`` undoes."""
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        row = db_users.get_by_id(db, user_id)
        if row is None:
            raise HTTPException(status_code=404, detail="user_not_found")
        _tenant_guard(actor, row.org_id)
        if row.id == actor["user_id"]:
            raise HTTPException(status_code=400, detail="cannot_deactivate_self")
        db_users.deactivate_user(db, user=row, actor_user_id=actor["user_id"], audit_ctx=ctx)
        return {"ok": True}
    finally:
        db.close()


@router.post(
    "/{user_id}/reactivate",
    response_model=AdminUserOut,
    # Phase B.3.c.1b + 3b-2 — destructive (re-enables a soft-deleted user).
    dependencies=[
        Depends(require_permission(PERM_USERS_UPDATE)),
        Depends(require_step_up(SCOPE_ADMIN_WRITE)),
    ],
)
async def reactivate(
    user_id: str,
    request: Request,
    actor=Depends(require_tenant_admin_or_above()),
) -> AdminUserOut:
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        row = db_users.get_by_id(db, user_id)
        if row is None:
            raise HTTPException(status_code=404, detail="user_not_found")
        _tenant_guard(actor, row.org_id)
        db_users.reactivate_user(db, user=row, actor_user_id=actor["user_id"], audit_ctx=ctx)
        db.refresh(row)
        return _serialise(row)
    finally:
        db.close()


@router.post(
    "/{user_id}/unlock",
    response_model=AdminUserOut,
    # Phase B.3.c.1b + 3b-2 — capability + step-up gate.
    dependencies=[
        Depends(require_permission(PERM_USERS_UNLOCK)),
        Depends(require_step_up(SCOPE_ADMIN_WRITE)),
    ],
)
async def unlock(
    user_id: str,
    request: Request,
    actor=Depends(require_tenant_admin_or_above()),
) -> AdminUserOut:
    """Admin-clears lockout state (e.g. user mistyped 5 times)."""
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        row = db_users.get_by_id(db, user_id)
        if row is None:
            raise HTTPException(status_code=404, detail="user_not_found")
        _tenant_guard(actor, row.org_id)
        lockout.admin_unlock(row)
        audit.record(
            db,
            kind="account_unlocked",
            org_id=row.org_id,
            user_id=row.id,
            actor_user_id=actor["user_id"],
            ip_address=ctx["ip"],
            user_agent=ctx["ua"],
            request_id=ctx["request_id"],
            commit=False,
            strict=True,
        )
        db.commit()
        db.refresh(row)
        return _serialise(row)
    finally:
        db.close()


@router.post(
    "/{user_id}/revoke-sessions",
    # Phase B.3.c.1b + 3b-2 — force-logout: capability + step-up gate.
    dependencies=[
        Depends(require_permission(PERM_USERS_MANAGE_SESSIONS)),
        Depends(require_step_up(SCOPE_ADMIN_WRITE)),
    ],
)
async def revoke_sessions(
    user_id: str,
    request: Request,
    actor=Depends(require_tenant_admin_or_above()),
) -> dict:
    """Force-logout from every device. Tokens stay valid until expiry
    (~15 min) but cannot be refreshed."""
    ctx = _request_ctx(request)
    db: Session = SessionLocal()
    try:
        row = db_users.get_by_id(db, user_id)
        if row is None:
            raise HTTPException(status_code=404, detail="user_not_found")
        _tenant_guard(actor, row.org_id)
        n = sessions.revoke_all_for_user(db, user_id=row.id, reason="admin_revoke", commit=False)
        audit.record(
            db,
            kind="all_sessions_revoked",
            org_id=row.org_id,
            user_id=row.id,
            actor_user_id=actor["user_id"],
            payload={"sessions_revoked": n, "by_admin": True},
            ip_address=ctx["ip"],
            user_agent=ctx["ua"],
            request_id=ctx["request_id"],
            commit=False,
            strict=True,
        )
        db.commit()
        return {"ok": True, "sessions_revoked": n}
    finally:
        db.close()


@router.post(
    "/{user_id}/reset-password",
    # Phase B.3.c.1b + 3b-2 — sets a new password for another user:
    # highest-risk destructive op; capability + step-up gate.
    dependencies=[
        Depends(require_permission(PERM_USERS_RESET_PASSWORD)),
        Depends(require_step_up(SCOPE_ADMIN_WRITE)),
    ],
)
async def admin_reset_password(
    user_id: str,
    body: dict,
    request: Request,
    actor=Depends(require_tenant_admin_or_above()),
) -> dict:
    """Admin sets a temporary password and forces a change on next login.

    Useful for first-login recovery. Body: ``{"temporary_password": "..."}``.
    """
    ctx = _request_ctx(request)
    new_password = (body or {}).get("temporary_password")
    if not new_password or not isinstance(new_password, str):
        raise HTTPException(status_code=400, detail="temporary_password_required")
    db: Session = SessionLocal()
    try:
        row = db_users.get_by_id(db, user_id)
        if row is None:
            raise HTTPException(status_code=404, detail="user_not_found")
        _tenant_guard(actor, row.org_id)
        try:
            db_users.change_password(
                db,
                user=row,
                new_password=new_password,
                actor_user_id=actor["user_id"],
                audit_ctx=ctx,
                revoke_other_sessions=True,
            )
        except db_users.PasswordPolicyError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "password_policy_violation",
                    "violations": [{"code": v.code, "message": v.message} for v in exc.violations],
                },
            ) from exc
        # Force the user to change it on next login.
        row.must_change_password = True
        db.commit()
        return {"ok": True}
    finally:
        db.close()
