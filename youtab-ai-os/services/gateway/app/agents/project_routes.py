"""Persistent Agent Workspace projects — /v1/projects (tenant+user scoped).

A Project is an owner-scoped grouping for Sessions/files/runs. Every route is
A01-scoped to ``(tenant_id, owner_user_id)`` derived from the authenticated
session — never from the request body — and a foreign/missing id returns 404
(non-probeable), matching the files surface.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from app.agents.project_models import AgentProject
from app.auth.dependencies import get_current_user
from app.db.database import SessionLocal
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

router = APIRouter(prefix="/v1/projects", tags=["projects"])


def _db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _now() -> datetime:
    return datetime.now(UTC)


def _out(p: AgentProject) -> dict[str, Any]:
    return {
        "id": p.id,
        "name": p.name,
        "description": p.description,
        "archived": bool(p.archived),
        "created_at": p.created_at.isoformat() if p.created_at else None,
        "updated_at": p.updated_at.isoformat() if p.updated_at else None,
    }


def _owned(db: Session, user: dict, project_id: str) -> AgentProject | None:
    return (
        db.query(AgentProject)
        .filter(
            AgentProject.id == project_id,
            AgentProject.tenant_id == user["tenant_id"],
            AgentProject.owner_user_id == user["user_id"],
        )
        .first()
    )


@router.post("")
async def create_project(
    payload: dict, user=Depends(get_current_user), db: Session = Depends(_db)
) -> dict[str, Any]:
    name = str(payload.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=422, detail="name_required")
    project = AgentProject(
        id="prj_" + uuid.uuid4().hex,
        tenant_id=user["tenant_id"],
        owner_user_id=user["user_id"],
        name=name[:200],
        description=(str(payload.get("description") or "").strip() or None),
        archived=False,
        created_at=_now(),
        updated_at=_now(),
    )
    db.add(project)
    db.commit()
    return _out(project)


@router.get("")
async def list_projects(
    user=Depends(get_current_user), db: Session = Depends(_db), archived: bool = False
) -> dict[str, Any]:
    rows = (
        db.query(AgentProject)
        .filter(
            AgentProject.tenant_id == user["tenant_id"],
            AgentProject.owner_user_id == user["user_id"],
            AgentProject.archived == bool(archived),
        )
        .order_by(AgentProject.updated_at.desc().nullslast(), AgentProject.created_at.desc())
        .all()
    )
    return {"projects": [_out(p) for p in rows]}


@router.get("/{project_id}")
async def get_project(
    project_id: str, user=Depends(get_current_user), db: Session = Depends(_db)
) -> dict[str, Any]:
    p = _owned(db, user, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="project_not_found")
    return _out(p)


@router.patch("/{project_id}")
async def update_project(
    project_id: str, payload: dict, user=Depends(get_current_user), db: Session = Depends(_db)
) -> dict[str, Any]:
    p = _owned(db, user, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="project_not_found")
    if "name" in payload:
        new_name = str(payload.get("name") or "").strip()
        if not new_name:
            raise HTTPException(status_code=422, detail="name_required")
        p.name = new_name[:200]
    if "description" in payload:
        p.description = str(payload.get("description") or "").strip() or None
    p.updated_at = _now()
    db.commit()
    return _out(p)


@router.post("/{project_id}/archive")
async def archive_project(
    project_id: str, payload: dict, user=Depends(get_current_user), db: Session = Depends(_db)
) -> dict[str, Any]:
    p = _owned(db, user, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="project_not_found")
    p.archived = bool(payload.get("archived", True))
    p.updated_at = _now()
    db.commit()
    return _out(p)


@router.delete("/{project_id}")
async def delete_project(
    project_id: str, user=Depends(get_current_user), db: Session = Depends(_db)
) -> dict[str, Any]:
    p = _owned(db, user, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="project_not_found")
    try:
        db.delete(p)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        # Sessions are durable user history. Deleting their Project must not
        # cascade or silently orphan them; archive the Project or explicitly
        # unfile/delete its Sessions first.
        raise HTTPException(status_code=409, detail="project_has_sessions") from exc
    return {"success": True, "id": project_id, "deleted": True}
