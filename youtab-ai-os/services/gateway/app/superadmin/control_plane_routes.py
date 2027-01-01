"""Audited Owner CRUD for control-plane domains that have no product ledger."""

from __future__ import annotations

import json
import uuid
from typing import Any

from app.auth import audit
from app.auth.dependencies import require_super_admin
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_ADMIN_WRITE
from app.db.database import SessionLocal
from app.db.superadmin_control_models import SuperadminControlRecord
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

router = APIRouter(prefix="/v1/superadmin/control-plane", tags=["superadmin"])

DOMAINS = frozenset(
    {
        "marketplace_listings",
        "marketplace_partners",
        "marketplace_policies",
        "kyc_reviews",
        "operator_chat",
        "owner_preferences",
        "notification_preferences",
        "data_governance",
        "fraud_controls",
        "compliance_controls",
        "documentation",
        "integrations",
        "emergency_actions",
    }
)
STATUSES = frozenset(
    {"draft", "pending", "active", "approved", "suspended", "rejected", "resolved", "retired"}
)


def _domain(value: str) -> str:
    if value not in DOMAINS:
        raise HTTPException(status_code=404, detail="unknown_control_plane_domain")
    return value


def _out(row: SuperadminControlRecord) -> dict[str, Any]:
    return {
        "id": row.id,
        "domain": row.domain,
        "name": row.name,
        "kind": row.kind,
        "status": row.status,
        "version": row.version,
        "config": row.config,
        "created_by": row.created_by,
        "updated_by": row.updated_by,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


class RecordBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=128)
    kind: str = Field(min_length=1, max_length=48, pattern=r"^[a-z][a-z0-9_]*$")
    status: str = Field(default="draft")
    config: dict[str, Any] = Field(default_factory=dict)
    reason: str = Field(min_length=3, max_length=255)
    step_up_token: str | None = Field(default=None, exclude=True)

    @field_validator("status")
    @classmethod
    def valid_status(cls, value: str) -> str:
        if value not in STATUSES:
            raise ValueError("unsupported control-plane status")
        return value

    @field_validator("config")
    @classmethod
    def bounded_config(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            encoded = json.dumps(value, separators=(",", ":"), sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError("config must be JSON serializable") from error
        if len(encoded.encode("utf-8")) > 32_768:
            raise ValueError("config exceeds 32 KiB")
        return value


class RecordUpdateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: str | None = None
    config: dict[str, Any] | None = None
    reason: str = Field(min_length=3, max_length=255)
    expected_version: int = Field(ge=1)
    step_up_token: str | None = Field(default=None, exclude=True)

    @field_validator("status")
    @classmethod
    def valid_status(cls, value: str | None) -> str | None:
        if value is not None and value not in STATUSES:
            raise ValueError("unsupported control-plane status")
        return value

    @field_validator("config")
    @classmethod
    def bounded_config(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None and len(json.dumps(value, separators=(",", ":")).encode()) > 32_768:
            raise ValueError("config exceeds 32 KiB")
        return value


@router.get("/{domain}")
async def list_records(domain: str, actor=Depends(require_super_admin())) -> dict[str, Any]:
    selected = _domain(domain)
    db = SessionLocal()
    try:
        query = db.query(SuperadminControlRecord).filter(SuperadminControlRecord.domain == selected)
        if selected in {"owner_preferences", "notification_preferences"}:
            query = query.filter(SuperadminControlRecord.name == actor["user_id"])
        rows = query.order_by(SuperadminControlRecord.updated_at.desc()).limit(1000).all()
        return {"domain": selected, "records": [_out(row) for row in rows]}
    finally:
        db.close()


@router.post("/{domain}", dependencies=[Depends(require_step_up(SCOPE_ADMIN_WRITE))])
async def create_record(
    domain: str,
    body: RecordBody,
    request: Request,
    actor=Depends(require_super_admin()),
) -> dict[str, Any]:
    selected = _domain(domain)
    name = actor["user_id"] if selected in {"owner_preferences", "notification_preferences"} else body.name
    db = SessionLocal()
    try:
        if (
            db.query(SuperadminControlRecord)
            .filter(SuperadminControlRecord.domain == selected, SuperadminControlRecord.name == name)
            .first()
        ):
            raise HTTPException(status_code=409, detail="control_record_already_exists")
        row = SuperadminControlRecord(
            id=str(uuid.uuid4()),
            domain=selected,
            name=name,
            kind=body.kind,
            status=body.status,
            version=1,
            config=body.config,
            created_by=actor["user_id"],
            updated_by=actor["user_id"],
        )
        db.add(row)
        audit.record(
            db,
            kind="superadmin_control_record_created",
            org_id=actor["tenant_id"],
            user_id=actor["user_id"],
            actor_user_id=actor["user_id"],
            payload={"record_id": row.id, "domain": selected, "name": name, "reason": body.reason},
            ip_address=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
            request_id=request.headers.get("x-request-id"),
            commit=False,
            strict=True,
        )
        db.commit()
        db.refresh(row)
        return _out(row)
    except HTTPException:
        db.rollback()
        raise
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@router.patch("/{domain}/{record_id}", dependencies=[Depends(require_step_up(SCOPE_ADMIN_WRITE))])
async def update_record(
    domain: str,
    record_id: str,
    body: RecordUpdateBody,
    request: Request,
    actor=Depends(require_super_admin()),
) -> dict[str, Any]:
    selected = _domain(domain)
    db = SessionLocal()
    try:
        row = (
            db.query(SuperadminControlRecord)
            .filter(SuperadminControlRecord.id == record_id, SuperadminControlRecord.domain == selected)
            .with_for_update()
            .first()
        )
        if row is None:
            raise HTTPException(status_code=404, detail="control_record_not_found")
        if selected in {"owner_preferences", "notification_preferences"} and row.name != actor["user_id"]:
            raise HTTPException(status_code=404, detail="control_record_not_found")
        if row.version != body.expected_version:
            raise HTTPException(status_code=409, detail="control_record_version_conflict")
        before_status = row.status
        if body.status is not None:
            row.status = body.status
        if body.config is not None:
            row.config = body.config
        row.version += 1
        row.updated_by = actor["user_id"]
        audit.record(
            db,
            kind="superadmin_control_record_updated",
            org_id=actor["tenant_id"],
            user_id=actor["user_id"],
            actor_user_id=actor["user_id"],
            payload={
                "record_id": row.id,
                "domain": selected,
                "from_status": before_status,
                "to_status": row.status,
                "version": row.version,
                "reason": body.reason,
            },
            ip_address=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
            request_id=request.headers.get("x-request-id"),
            commit=False,
            strict=True,
        )
        db.commit()
        db.refresh(row)
        return _out(row)
    except HTTPException:
        db.rollback()
        raise
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


__all__ = ["DOMAINS", "router"]
