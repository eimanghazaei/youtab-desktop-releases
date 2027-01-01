import hashlib
import secrets
import uuid
from datetime import UTC, datetime

from app.auth.dependencies import (
    get_current_user,
    inference_workspace_binding,
    require_active_account_session,
)
from app.auth.register_service import personal_tenant_id
from app.db.apikey_models import APIKey
from app.db.database import SessionLocal
from app.usage.routes import _retail_account
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/apikeys", tags=["apikeys"])


def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def active_key_owner(user=Depends(get_current_user), database: Session = Depends(db)):
    require_active_account_session(database, user=user)
    return user


class CreateKeyRequest(BaseModel):
    name: str
    scopes: list[str] = ["chat:write"]
    rate_limit: str = "100/min"


class CreateSimorghKeyRequest(BaseModel):
    name: str
    workspace_id: str | None = None
    expires_at: datetime


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


@router.get("")
async def list_keys(user=Depends(active_key_owner), database: Session = Depends(db)):
    # API keys are personal credentials, not a tenant-wide catalogue.  The
    # previous unscoped query returned every key in the installation to any
    # authenticated account, including the key ids needed by the revoke route.
    # Bind both reads and mutations to the same server-authenticated principal
    # used by key creation; neither value may come from request input.
    rows = (
        database.query(APIKey)
        .filter(
            APIKey.org_id == user["tenant_id"],
            APIKey.user_id == user["user_id"],
        )
        .all()
    )

    return {
        "keys": [
            {
                "id": r.id,
                "org_id": r.org_id,
                "user_id": r.user_id,
                "name": r.name,
                "scopes": r.scopes,
                "rate_limit": r.rate_limit,
                "key_kind": r.key_kind,
                "workspace_id": r.workspace_id,
                "expires_at": r.expires_at.isoformat() if r.expires_at else None,
                "usage_count": r.usage_count,
                "last_used_at": r.last_used_at.isoformat() if r.last_used_at else None,
                "active": r.active,
            }
            for r in rows
        ]
    }


@router.post("/create")
async def create_key_route(
    req: CreateKeyRequest, user=Depends(active_key_owner), database: Session = Depends(db)
):
    raw_key = "ytb_" + secrets.token_hex(32)

    item = APIKey(
        id=str(uuid.uuid4()),
        org_id=user["tenant_id"],
        user_id=user["user_id"],
        name=req.name,
        hashed_key=hash_key(raw_key),
        scopes=",".join(req.scopes),
        rate_limit=req.rate_limit,
        usage_count=0,
        last_used_at=None,
        active=True,
    )

    database.add(item)
    database.commit()

    return {"api_key": raw_key, "key_id": item.id}


@router.post("/simorgh/create")
async def create_simorgh_key(
    req: CreateSimorghKeyRequest, user=Depends(active_key_owner), database: Session = Depends(db)
):
    _retail_account(database, user)
    if not req.name.strip() or (req.workspace_id is not None and not req.workspace_id.strip()):
        raise HTTPException(status_code=422, detail="key_name_or_workspace_required")
    if req.expires_at.tzinfo is None or req.expires_at <= datetime.now(UTC):
        raise HTTPException(status_code=422, detail="key_expiry_invalid")
    tenant_id, organization_id, workspace_id = inference_workspace_binding(
        database, user_id=user["user_id"], workspace_id=req.workspace_id
    )
    if tenant_id != user["tenant_id"]:
        raise HTTPException(status_code=403, detail="inference_workspace_denied")
    if (organization_id is None) != (tenant_id == personal_tenant_id(user["user_id"])):
        raise HTTPException(status_code=403, detail="simorgh_organization_key_unavailable")
    raw_key = "YTB_" + secrets.token_hex(32)
    item = APIKey(
        id=str(uuid.uuid4()),
        org_id=tenant_id,
        user_id=user["user_id"],
        name=req.name.strip(),
        hashed_key=hash_key(raw_key),
        scopes="simorgh:invoke",
        rate_limit="pending",
        usage_count=0,
        active=True,
        key_kind="simorgh_customer",
        workspace_id=workspace_id,
        expires_at=req.expires_at,
    )
    database.add(item)
    database.commit()
    return {"api_key": raw_key, "key_id": item.id}


@router.post("/{key_id}/revoke")
async def revoke_key(key_id: str, user=Depends(active_key_owner), database: Session = Depends(db)):
    key = (
        database.query(APIKey)
        .filter(
            APIKey.id == key_id,
            APIKey.org_id == user["tenant_id"],
            APIKey.user_id == user["user_id"],
        )
        .first()
    )

    if not key:
        return {"success": False, "detail": "key_not_found"}

    key.active = False
    database.commit()

    return {"success": True, "key_id": key_id, "active": False}
