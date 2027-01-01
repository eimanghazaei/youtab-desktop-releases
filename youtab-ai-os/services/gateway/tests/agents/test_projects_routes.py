"""/v1/projects — persistent, owner-scoped Agent Workspace projects.

Exercises the real SQL scoping against an in-memory SQLite ``agent_projects``
table (no query mocks), so the A01 tenant+owner filter is genuinely proven for
create/list/get/update/archive/delete.
"""

from __future__ import annotations

import pytest
from app.agents import project_routes as pr
from app.agents.project_models import AgentProject
from app.agents.session_models import AgentSession
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker


@pytest.fixture()
def session():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    AgentProject.__table__.create(bind=engine, checkfirst=True)
    AgentSession.__table__.create(bind=engine, checkfirst=True)
    db = sessionmaker(bind=engine)()
    try:
        yield db
    finally:
        db.close()


def _user(tenant="t1", uid="u1"):
    return {"tenant_id": tenant, "user_id": uid}


@pytest.mark.asyncio
async def test_create_and_list_scoped_to_owner(session):
    a = await pr.create_project({"name": "Alpha", "description": "d"}, user=_user(), db=session)
    assert a["name"] == "Alpha" and a["archived"] is False and a["id"].startswith("prj_")
    # another user in the same tenant creates their own
    await pr.create_project({"name": "Bravo"}, user=_user(uid="u2"), db=session)

    mine = await pr.list_projects(user=_user(), db=session)
    names = {p["name"] for p in mine["projects"]}
    assert names == {"Alpha"}  # not u2's "Bravo"


@pytest.mark.asyncio
async def test_create_requires_name(session):
    with pytest.raises(HTTPException) as exc:
        await pr.create_project({"name": "   "}, user=_user(), db=session)
    assert exc.value.status_code == 422


@pytest.mark.asyncio
async def test_get_update_archive_delete_are_owner_scoped(session):
    p = await pr.create_project({"name": "Proj"}, user=_user(), db=session)
    pid = p["id"]

    # owner can update
    upd = await pr.update_project(
        pid, {"name": "Renamed", "description": "x"}, user=_user(), db=session
    )
    assert upd["name"] == "Renamed" and upd["description"] == "x"

    # another user cannot get / update / archive / delete
    for call in (
        lambda: pr.get_project(pid, user=_user(uid="u2"), db=session),
        lambda: pr.update_project(pid, {"name": "hax"}, user=_user(uid="u2"), db=session),
        lambda: pr.archive_project(pid, {"archived": True}, user=_user(uid="u2"), db=session),
        lambda: pr.delete_project(pid, user=_user(uid="u2"), db=session),
    ):
        with pytest.raises(HTTPException) as exc:
            await call()
        assert exc.value.status_code == 404
    # untouched
    assert session.get(AgentProject, pid).name == "Renamed"

    # owner archives then it drops out of the default (active) list
    await pr.archive_project(pid, {"archived": True}, user=_user(), db=session)
    active = await pr.list_projects(user=_user(), db=session)
    assert pid not in {p["id"] for p in active["projects"]}
    archived = await pr.list_projects(user=_user(), db=session, archived=True)
    assert pid in {p["id"] for p in archived["projects"]}

    # owner deletes
    out = await pr.delete_project(pid, user=_user(), db=session)
    assert out["deleted"] and session.get(AgentProject, pid) is None


@pytest.mark.asyncio
async def test_project_with_session_history_must_be_archived_not_deleted(session):
    project = await pr.create_project({"name": "durable"}, user=_user(), db=session)
    session.add(
        AgentSession(
            id="ses_history",
            tenant_id="t1",
            owner_user_id="u1",
            project_id=project["id"],
            title="history",
            archived=False,
            created_at=pr._now(),
            updated_at=pr._now(),
        )
    )
    session.commit()

    with pytest.raises(HTTPException) as blocked:
        await pr.delete_project(project["id"], user=_user(), db=session)
    assert (blocked.value.status_code, blocked.value.detail) == (409, "project_has_sessions")
    assert session.get(AgentProject, project["id"]) is not None
    assert session.get(AgentSession, "ses_history") is not None

    archived = await pr.archive_project(project["id"], {"archived": True}, user=_user(), db=session)
    assert archived["archived"] is True
