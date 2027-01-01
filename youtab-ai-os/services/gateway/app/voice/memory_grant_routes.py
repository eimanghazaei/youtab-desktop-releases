"""Authenticated personal control surface for Voice long-term Memory."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime

from app.auth.dependencies import get_current_user
from app.db.database import SessionLocal
from app.voice.memory_grant_service import (
    VoiceMemoryGrantPrincipalError,
    VoiceMemoryGrantStatus,
    enable_personal_voice_memory,
    read_personal_voice_memory_grant,
    revoke_personal_voice_memory,
)
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/voice/memory-grant", tags=["voice"])


def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


class EnableVoiceMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expires_at: datetime | None = None


class VoiceMemoryGrantResponse(BaseModel):
    enabled: bool
    capability: str
    grant_epoch: int | None
    expires_at: datetime | None
    revoked_at: datetime | None
    changed: bool


def _response(status: VoiceMemoryGrantStatus) -> VoiceMemoryGrantResponse:
    return VoiceMemoryGrantResponse(**asdict(status))


def _request_context(request: Request) -> dict[str, str | None]:
    return {
        "request_id": request.headers.get("x-request-id"),
        "ip_address": request.client.host if request.client else None,
        "user_agent": request.headers.get("user-agent"),
    }


@router.get("", response_model=VoiceMemoryGrantResponse)
async def read_voice_memory_grant(
    user=Depends(get_current_user), database: Session = Depends(db)
) -> VoiceMemoryGrantResponse:
    try:
        status = read_personal_voice_memory_grant(
            database, tenant_id=user["tenant_id"], user_id=user["user_id"]
        )
    except SQLAlchemyError as exc:
        database.rollback()
        raise HTTPException(status_code=503, detail="voice_memory_authority_unavailable") from exc
    return _response(status)


@router.put("", response_model=VoiceMemoryGrantResponse)
async def enable_voice_memory_grant(
    body: EnableVoiceMemoryRequest,
    request: Request,
    user=Depends(get_current_user),
    database: Session = Depends(db),
) -> VoiceMemoryGrantResponse:
    try:
        status = enable_personal_voice_memory(
            database,
            tenant_id=user["tenant_id"],
            user_id=user["user_id"],
            expires_at=body.expires_at,
            **_request_context(request),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except VoiceMemoryGrantPrincipalError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        database.rollback()
        raise HTTPException(status_code=503, detail="voice_memory_authority_unavailable") from exc
    return _response(status)


@router.delete("", response_model=VoiceMemoryGrantResponse)
async def revoke_voice_memory_grant(
    request: Request,
    user=Depends(get_current_user),
    database: Session = Depends(db),
) -> VoiceMemoryGrantResponse:
    try:
        status = revoke_personal_voice_memory(
            database,
            tenant_id=user["tenant_id"],
            user_id=user["user_id"],
            **_request_context(request),
        )
    except VoiceMemoryGrantPrincipalError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        database.rollback()
        raise HTTPException(status_code=503, detail="voice_memory_authority_unavailable") from exc
    return _response(status)


__all__ = ["router"]
