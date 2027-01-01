"""Owner self-service session inventory and bounded revocation."""

from __future__ import annotations

from datetime import UTC, datetime

from app.auth import audit, sessions
from app.auth.dependencies import require_super_admin
from app.auth.step_up_dep import require_step_up
from app.auth.step_up_models import SCOPE_ADMIN_WRITE
from app.db.database import SessionLocal
from app.db.user_models import UserSession
from fastapi import APIRouter, Depends, HTTPException, Request

router = APIRouter(prefix="/v1/superadmin/me/sessions", tags=["superadmin"])


@router.get("")
async def list_my_sessions(actor=Depends(require_super_admin())) -> dict:
    db = SessionLocal()
    try:
        now = datetime.now(UTC)
        rows = (
            db.query(UserSession)
            .filter(
                UserSession.user_id == actor["user_id"],
                UserSession.revoked.is_(False),
                UserSession.expires_at > now,
            )
            .order_by(UserSession.last_used_at.desc(), UserSession.issued_at.desc())
            .all()
        )
        return {
            "sessions": [
                {
                    "id": row.id,
                    "issued_at": row.issued_at,
                    "expires_at": row.expires_at,
                    "last_used_at": row.last_used_at,
                    "device_label": row.device_label,
                    "ip_address": row.ip_address,
                    "user_agent": row.user_agent,
                }
                for row in rows
            ]
        }
    finally:
        db.close()


@router.delete("/{session_id}", dependencies=[Depends(require_step_up(SCOPE_ADMIN_WRITE))])
async def revoke_my_session(
    session_id: str,
    request: Request,
    actor=Depends(require_super_admin()),
) -> dict:
    db = SessionLocal()
    try:
        row = (
            db.query(UserSession)
            .filter(UserSession.id == session_id, UserSession.user_id == actor["user_id"])
            .first()
        )
        if row is None:
            raise HTTPException(status_code=404, detail="session_not_found")
        sessions.revoke(db, row, reason="owner_self_service", commit=False)
        audit.record(
            db,
            kind="owner_session_revoked",
            org_id=actor["tenant_id"],
            user_id=actor["user_id"],
            actor_user_id=actor["user_id"],
            payload={"session_id": row.id},
            ip_address=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
            request_id=request.headers.get("x-request-id"),
            commit=False,
            strict=True,
        )
        db.commit()
        return {"ok": True, "session_id": row.id}
    finally:
        db.close()


__all__ = ["router"]
