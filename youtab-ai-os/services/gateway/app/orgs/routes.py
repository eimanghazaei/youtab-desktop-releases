"""Organisation and user management — the surface the superadmin panel will use.

What this was
-------------
Mounted at ``app/main.py`` since ``1a76171`` (2026-05-10) with **no
authentication of any kind**: no ``get_current_user``, no role gate, no
router-level dependency, and no authenticating middleware above it. For 91 days
any anonymous caller on the public internet could:

* ``POST /v1/orgs/users/create`` — create a user in any ``org_id``, with any
  ``role``, ``active=True``, and a ``hashed_password`` of their choosing;
* ``POST /v1/orgs/users/{id}/role/{role}`` — change any user's role;
* ``POST /v1/orgs/users/{id}/deactivate`` — deactivate any user;
* ``GET /v1/orgs`` and ``GET /v1/orgs/{id}/users`` — enumerate every
  organisation and every user in one.

Supplying the password hash is what turned this from a privilege bug into an
account: an attacker picks a hash whose preimage they know and then logs in
through the front door. Confirmed reachable — the endpoint returned 200 from
the public internet with no token on 2026-08-09.

What it is now
--------------
The routes are right; the absence of a lock was the defect. So every route
carries a role gate rather than being deleted or blocked at the edge — this is
the surface organisation management is going to be built on.

Three rules, applied to all six routes:

**Every route is gated, including the reads.** A list of every organisation and
every username in the platform is not public information, and a GET that
enumerates them is not a lesser exposure than a POST that changes one.

**The server owns identity, roles and secrets.** ``hashed_password`` is gone
from the request model entirely — the server hashes, always. ``role`` is
validated against the known set rather than stored as whatever arrived.
``active`` is never client-supplied.

**Every mutation is recorded.** Who did it, to whom, from where, with the
before and after value, into ``auth_audit_log`` — which already exists and
already carries ``actor_user_id``, so this needs no migration. An admin surface
whose actions cannot be reconstructed afterwards is one incident away from
being useless, and the first incident is the one you most want the trail for.
"""

import json
import uuid

from app.auth.dependencies import (
    require_permission,
    require_super_admin,
    require_tenant_admin_or_above,
)
from app.auth.permissions_catalog import (
    PERM_ORGS_CREATE,
    PERM_ORGS_READ,
    PERM_USERS_CREATE,
    PERM_USERS_DELETE,
    PERM_USERS_READ,
    PERM_USERS_UPDATE,
)
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_ADMIN_WRITE
from app.db.database import SessionLocal
from app.db.org_models import Organization
from app.db.user_models import (
    ROLE_OPERATOR,
    ROLE_SUPER_ADMIN,
    ROLE_SUPPORT,
    ROLE_TENANT_ADMIN,
    ROLE_VIEWER,
    AuthAuditLog,
    User,
)
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/orgs", tags=["organizations"])

#: Roles a caller may assign. Anything else is refused rather than stored — the
#: old handler wrote `req.role` verbatim, so an unknown string became a role
#: nothing in the system had a policy for.
ASSIGNABLE_ROLES = frozenset({ROLE_VIEWER, ROLE_OPERATOR, ROLE_SUPPORT, ROLE_TENANT_ADMIN})


def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _ctx(request: Request) -> dict:
    """Who and where, for the audit row."""
    return {
        "ip_address": request.client.host if request.client else None,
        "user_agent": request.headers.get("user-agent"),
        "request_id": request.headers.get("x-request-id"),
    }


def _audit(
    database: Session,
    request: Request,
    *,
    kind: str,
    org_id: str,
    actor: dict,
    user_id: str | None = None,
    payload: dict | None = None,
) -> None:
    """Stage an audit row in the CALLER'S transaction. Never commits, never swallows.

    `audit.record()` is the right tool nearly everywhere: it commits on its own
    and it catches its own failures, because an audit write must not break a
    login. Here both of those are wrong.

    Committing separately means the mutation lands and the audit row is a second,
    independent write that can fail on its own — and because `record()` swallows
    that failure, the route would return success for a role change with no record
    of who made it. Swallowing means we would go on trusting a log that can
    silently not exist, which is worse than having no log at all: nobody audits a
    log they know is unreliable, and everybody trusts one they think is complete.

    So the row is staged here and the caller commits once. If the audit insert
    fails, the exception propagates and the mutation goes with it. The change
    does not stand without its record.
    """
    ctx = _ctx(request)
    database.add(
        AuthAuditLog(
            org_id=org_id,
            user_id=user_id,
            kind=kind,
            payload=json.dumps(payload) if payload is not None else None,
            ip_address=(ctx["ip_address"] or "")[:255] or None,
            user_agent=(ctx["user_agent"] or "")[:512] or None,
            request_id=ctx["request_id"],
            actor_user_id=actor["user_id"],
        )
    )


class CreateOrgRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=200)
    plan: str = Field("free", max_length=64)
    # Temporary production-edge transport consumed by ``require_step_up``.
    # Excluded so handlers cannot accidentally persist or echo the bearer token.
    step_up_token: str | None = Field(default=None, max_length=8192, exclude=True, repr=False)


class CreateUserRequest(BaseModel):
    """`hashed_password` is gone; the server is the sole author of the hash.

    A caller could previously choose the hash stored against a new account,
    which is what made unauthenticated user creation into unauthenticated
    *access*: pick a hash whose preimage you know, then sign in normally.

    KNOWN AND NOT SOLVED HERE: the row this produces has no email and an
    unusable hash, and `password_reset_service` finds accounts by email — so
    the account cannot currently be signed into by anybody. That is reported to
    the Owner, not patched over from inside this route.
    """

    model_config = ConfigDict(extra="forbid")

    org_id: str = Field(..., min_length=1, max_length=128)
    username: str = Field(..., min_length=1, max_length=128)
    role: str = Field("viewer", max_length=32)
    step_up_token: str | None = Field(default=None, max_length=8192, exclude=True, repr=False)

    @field_validator("role")
    @classmethod
    def _known_role(cls, value: str) -> str:
        if value not in ASSIGNABLE_ROLES:
            raise ValueError(f"unknown role {value!r}; expected one of {sorted(ASSIGNABLE_ROLES)}")
        return value


@router.post(
    "/create",
    dependencies=[
        Depends(require_permission(PERM_ORGS_CREATE)),
        Depends(require_step_up(SCOPE_ADMIN_WRITE)),
    ],
)
async def create_org(
    req: CreateOrgRequest,
    request: Request,
    actor=Depends(require_super_admin()),
    database: Session = Depends(db),
):
    """Create an organisation. Superadmin only — this is platform-level."""
    org = Organization(
        id="org_" + str(uuid.uuid4()),
        name=req.name,
        plan=req.plan,
        active=True,
    )
    database.add(org)
    _audit(
        database,
        request,
        kind="org_created",
        org_id=org.id,
        actor=actor,
        payload={"name": org.name, "plan": org.plan},
    )
    database.commit()
    return {"success": True, "org_id": org.id, "name": org.name, "plan": org.plan}


@router.get("", dependencies=[Depends(require_permission(PERM_ORGS_READ))])
async def list_orgs(
    actor=Depends(require_super_admin()),
    database: Session = Depends(db),
):
    """Every organisation on the platform. Gated for the obvious reason."""
    rows = database.query(Organization).all()
    return {
        "organizations": [
            {"id": r.id, "name": r.name, "plan": r.plan, "active": r.active} for r in rows
        ]
    }


@router.post(
    "/users/create",
    dependencies=[
        Depends(require_permission(PERM_USERS_CREATE)),
        Depends(require_step_up(SCOPE_ADMIN_WRITE)),
    ],
)
async def create_user(
    req: CreateUserRequest,
    request: Request,
    actor=Depends(require_tenant_admin_or_above()),
    database: Session = Depends(db),
):
    """Create a user. A tenant admin may only create inside their own tenant."""
    if actor["role"] != ROLE_SUPER_ADMIN and req.org_id != actor["tenant_id"]:
        raise HTTPException(
            status_code=403,
            detail={
                "detail": "A tenant admin can only create users in their own organisation.",
                "type_slug": "orgs/cross-tenant-write",
            },
        )

    user = User(
        id="user_" + str(uuid.uuid4()),
        org_id=req.org_id,
        username=req.username,
        # Never from the request. A caller choosing the stored hash picks one
        # whose preimage they know, which is what made unauthenticated user
        # creation into unauthenticated access.
        hashed_password="!",
        role=req.role,
        active=True,
    )
    database.add(user)
    from app.office.provisioning_service import provision_private_workspace

    provision_private_workspace(
        database,
        user=user,
        source="organization_admin_user_creation",
        actor_user_id=actor["user_id"],
        correlation_ref=f"correlation:org-user:{request.headers.get('x-request-id') or user.id}",
    )
    _audit(
        database,
        request,
        kind="user_created",
        org_id=user.org_id,
        actor=actor,
        user_id=user.id,
        payload={"username": user.username, "email": user.email, "role": user.role},
    )
    database.commit()
    return {
        "success": True,
        "user_id": user.id,
        "org_id": user.org_id,
        "username": user.username,
        "role": user.role,
    }


@router.get(
    "/{org_id}/users",
    dependencies=[Depends(require_permission(PERM_USERS_READ))],
)
async def list_org_users(
    org_id: str,
    actor=Depends(require_tenant_admin_or_above()),
    database: Session = Depends(db),
):
    """Users in one organisation. A tenant admin sees only their own."""
    if actor["role"] != ROLE_SUPER_ADMIN and org_id != actor["tenant_id"]:
        raise HTTPException(
            status_code=403,
            detail={
                "detail": "A tenant admin can only list users in their own organisation.",
                "type_slug": "orgs/cross-tenant-read",
            },
        )

    rows = database.query(User).filter(User.org_id == org_id).all()
    return {
        "users": [
            {
                "id": r.id,
                "org_id": r.org_id,
                "username": r.username,
                "role": r.role,
                "active": r.active,
            }
            for r in rows
        ]
    }


@router.post(
    "/users/{user_id}/role/{role}",
    dependencies=[
        Depends(require_permission(PERM_USERS_UPDATE)),
        Depends(require_step_up(SCOPE_ADMIN_WRITE)),
    ],
)
async def update_user_role(
    user_id: str,
    role: str,
    request: Request,
    actor=Depends(require_tenant_admin_or_above()),
    database: Session = Depends(db),
):
    """Change a user's role. The previous value is recorded, not just the new one."""
    if role not in ASSIGNABLE_ROLES:
        raise HTTPException(
            status_code=422,
            detail={
                "detail": f"unknown role {role!r}; expected one of {sorted(ASSIGNABLE_ROLES)}",
                "type_slug": "orgs/unknown-role",
            },
        )

    user = database.query(User).filter(User.id == user_id).first()
    if not user:
        # Left exactly as it was. Reporting a missing user as HTTP 200 is the
        # same shape as a refused call returning 200 — but changing it is a
        # response-contract change to an existing caller, and this PR is about
        # putting authentication on these routes and nothing else.
        return {"success": False, "detail": "user_not_found"}

    if actor["role"] != ROLE_SUPER_ADMIN and user.org_id != actor["tenant_id"]:
        raise HTTPException(status_code=403, detail="orgs/cross-tenant-write")

    previous = user.role
    user.role = role
    _audit(
        database,
        request,
        kind="user_role_changed",
        org_id=user.org_id,
        actor=actor,
        user_id=user.id,
        payload={"from": previous, "to": role},
    )
    database.commit()
    return {"success": True, "user_id": user.id, "role": user.role}


@router.post(
    "/users/{user_id}/deactivate",
    dependencies=[
        Depends(require_permission(PERM_USERS_DELETE)),
        Depends(require_step_up(SCOPE_ADMIN_WRITE)),
    ],
)
async def deactivate_user(
    user_id: str,
    request: Request,
    actor=Depends(require_tenant_admin_or_above()),
    database: Session = Depends(db),
):
    user = database.query(User).filter(User.id == user_id).first()
    if not user:
        # Unchanged, for the same reason as the role route above.
        return {"success": False, "detail": "user_not_found"}

    if actor["role"] != ROLE_SUPER_ADMIN and user.org_id != actor["tenant_id"]:
        raise HTTPException(status_code=403, detail="orgs/cross-tenant-write")

    user.active = False
    _audit(
        database,
        request,
        kind="user_deactivated",
        org_id=user.org_id,
        actor=actor,
        user_id=user.id,
    )
    database.commit()
    return {"success": True, "user_id": user.id, "active": user.active}
