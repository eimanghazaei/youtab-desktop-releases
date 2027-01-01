"""Persistent Agent Workspace sessions — /v1/sessions (tenant+user scoped).

A Session is an owner-scoped working thread that groups an Agent's runs, and may
belong to a Project. Every route is A01-scoped to ``(tenant_id, owner_user_id)``
derived from the authenticated session — never from the request body — and a
foreign/missing id returns 404 (non-probeable), matching the projects and files
surfaces. A supplied ``project_id`` must reference a Project owned by the same
(tenant, user), else 422 — a session cannot be filed under someone else's
Project or a non-existent one.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from app.agents.project_models import AgentProject
from app.agents.session_models import AgentSession
from app.auth.dependencies import get_current_user
from app.db.database import SessionLocal
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/sessions", tags=["sessions"])


def _db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _now() -> datetime:
    return datetime.now(UTC)


def _out(s: AgentSession) -> dict[str, Any]:
    return {
        "id": s.id,
        "title": s.title,
        "project_id": s.project_id,
        "archived": bool(s.archived),
        "created_at": s.created_at.isoformat() if s.created_at else None,
        "updated_at": s.updated_at.isoformat() if s.updated_at else None,
    }


def _owned(db: Session, user: dict, session_id: str) -> AgentSession | None:
    return (
        db.query(AgentSession)
        .filter(
            AgentSession.id == session_id,
            AgentSession.tenant_id == user["tenant_id"],
            AgentSession.owner_user_id == user["user_id"],
        )
        .first()
    )


def _validate_project(db: Session, user: dict, project_id: str | None) -> str | None:
    """A supplied project_id must be a Project owned by this (tenant, user)."""
    if project_id is None:
        return None
    pid = str(project_id).strip()
    if not pid:
        return None
    owned = (
        db.query(AgentProject)
        .filter(
            AgentProject.id == pid,
            AgentProject.tenant_id == user["tenant_id"],
            AgentProject.owner_user_id == user["user_id"],
        )
        .first()
    )
    if owned is None:
        raise HTTPException(status_code=422, detail="unknown_project")
    return pid


@router.post("")
async def create_session(
    payload: dict, user=Depends(get_current_user), db: Session = Depends(_db)
) -> dict[str, Any]:
    title = str(payload.get("title") or "").strip() or None
    project_id = _validate_project(db, user, payload.get("project_id"))
    session = AgentSession(
        id="ses_" + uuid.uuid4().hex,
        tenant_id=user["tenant_id"],
        owner_user_id=user["user_id"],
        project_id=project_id,
        title=title[:200] if title else None,
        archived=False,
        created_at=_now(),
        updated_at=_now(),
    )
    db.add(session)
    db.commit()
    return _out(session)


@router.get("")
async def list_sessions(
    user=Depends(get_current_user),
    db: Session = Depends(_db),
    archived: bool = False,
    project_id: str | None = None,
) -> dict[str, Any]:
    q = db.query(AgentSession).filter(
        AgentSession.tenant_id == user["tenant_id"],
        AgentSession.owner_user_id == user["user_id"],
        AgentSession.archived == bool(archived),
    )
    if project_id is not None and str(project_id).strip():
        q = q.filter(AgentSession.project_id == str(project_id).strip())
    rows = q.order_by(
        AgentSession.updated_at.desc().nullslast(), AgentSession.created_at.desc()
    ).all()
    return {"sessions": [_out(s) for s in rows]}


@router.get("/{session_id}")
async def get_session(
    session_id: str, user=Depends(get_current_user), db: Session = Depends(_db)
) -> dict[str, Any]:
    s = _owned(db, user, session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="session_not_found")
    return _out(s)


@router.patch("/{session_id}")
async def update_session(
    session_id: str, payload: dict, user=Depends(get_current_user), db: Session = Depends(_db)
) -> dict[str, Any]:
    s = _owned(db, user, session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="session_not_found")
    if "title" in payload:
        new_title = str(payload.get("title") or "").strip() or None
        s.title = new_title[:200] if new_title else None
    if "project_id" in payload:
        # Explicit null unfiles the session; a value must be an owned Project.
        raw = payload.get("project_id")
        s.project_id = None if raw is None else _validate_project(db, user, raw)
    s.updated_at = _now()
    db.commit()
    return _out(s)


@router.post("/{session_id}/archive")
async def archive_session(
    session_id: str, payload: dict, user=Depends(get_current_user), db: Session = Depends(_db)
) -> dict[str, Any]:
    s = _owned(db, user, session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="session_not_found")
    s.archived = bool(payload.get("archived", True))
    s.updated_at = _now()
    db.commit()
    return _out(s)


@router.delete("/{session_id}")
async def delete_session(
    session_id: str, user=Depends(get_current_user), db: Session = Depends(_db)
) -> dict[str, Any]:
    s = _owned(db, user, session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="session_not_found")
    try:
        db.delete(s)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        # Run association is the durable history needed to find an engine-owned
        # run after reload/restart. Never cascade it away with its Session.
        raise HTTPException(status_code=409, detail="session_has_runs") from exc
    return {"success": True, "id": session_id, "deleted": True}
