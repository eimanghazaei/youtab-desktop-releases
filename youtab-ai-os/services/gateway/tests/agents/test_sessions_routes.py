"""/v1/sessions — persistent, owner-scoped Agent Workspace sessions.

Exercises the real SQL scoping against in-memory SQLite ``agent_sessions`` +
``agent_projects`` tables (no query mocks), so the A01 tenant+owner filter and
the owned-project link rule are genuinely proven for
create/list/get/update/archive/delete.
"""

from __future__ import annotations

import pytest
from app.agents import session_routes as sr
from app.agents.project_models import AgentProject
from app.agents.session_models import AgentSession
from app.agents.session_run_models import AgentSessionRun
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
    AgentSessionRun.__table__.create(bind=engine, checkfirst=True)
    db = sessionmaker(bind=engine)()
    try:
        yield db
    finally:
        db.close()


def _user(tenant="t1", uid="u1"):
    return {"tenant_id": tenant, "user_id": uid}


async def _make_project(session, user, name="P"):
    from app.agents import project_routes as pr

    return await pr.create_project({"name": name}, user=user, db=session)


@pytest.mark.asyncio
async def test_create_and_list_scoped_to_owner(session):
    a = await sr.create_session({"title": "Alpha"}, user=_user(), db=session)
    assert a["title"] == "Alpha" and a["archived"] is False and a["id"].startswith("ses_")
    # untitled is allowed
    b = await sr.create_session({}, user=_user(), db=session)
    assert b["title"] is None
    # another user in the same tenant creates their own
    await sr.create_session({"title": "Bravo"}, user=_user(uid="u2"), db=session)

    mine = await sr.list_sessions(user=_user(), db=session)
    titles = {s["title"] for s in mine["sessions"]}
    assert titles == {"Alpha", None}  # not u2's "Bravo"


@pytest.mark.asyncio
async def test_project_link_must_be_owned(session):
    # a project owned by u1
    proj = await _make_project(session, _user(), name="Owned")
    ok = await sr.create_session(
        {"title": "linked", "project_id": proj["id"]}, user=_user(), db=session
    )
    assert ok["project_id"] == proj["id"]

    # u2 cannot file a session under u1's project
    with pytest.raises(HTTPException) as exc:
        await sr.create_session(
            {"title": "hax", "project_id": proj["id"]}, user=_user(uid="u2"), db=session
        )
    assert exc.value.status_code == 422

    # unknown project id -> 422
    with pytest.raises(HTTPException) as exc:
        await sr.create_session({"project_id": "prj_nope"}, user=_user(), db=session)
    assert exc.value.status_code == 422


@pytest.mark.asyncio
async def test_list_filter_by_project(session):
    p1 = await _make_project(session, _user(), name="One")
    p2 = await _make_project(session, _user(), name="Two")
    await sr.create_session({"title": "s1", "project_id": p1["id"]}, user=_user(), db=session)
    await sr.create_session({"title": "s2", "project_id": p2["id"]}, user=_user(), db=session)
    await sr.create_session({"title": "loose"}, user=_user(), db=session)

    only_p1 = await sr.list_sessions(user=_user(), db=session, project_id=p1["id"])
    assert {s["title"] for s in only_p1["sessions"]} == {"s1"}


@pytest.mark.asyncio
async def test_get_update_archive_delete_are_owner_scoped(session):
    s = await sr.create_session({"title": "S"}, user=_user(), db=session)
    sid = s["id"]

    # owner can rename + unfile (explicit null project_id)
    upd = await sr.update_session(
        sid, {"title": "Renamed", "project_id": None}, user=_user(), db=session
    )
    assert upd["title"] == "Renamed" and upd["project_id"] is None

    # another user cannot get / update / archive / delete
    for call in (
        lambda: sr.get_session(sid, user=_user(uid="u2"), db=session),
        lambda: sr.update_session(sid, {"title": "hax"}, user=_user(uid="u2"), db=session),
        lambda: sr.archive_session(sid, {"archived": True}, user=_user(uid="u2"), db=session),
        lambda: sr.delete_session(sid, user=_user(uid="u2"), db=session),
    ):
        with pytest.raises(HTTPException) as exc:
            await call()
        assert exc.value.status_code == 404
    assert session.get(AgentSession, sid).title == "Renamed"

    # owner archives -> drops out of default (active) list
    await sr.archive_session(sid, {"archived": True}, user=_user(), db=session)
    active = await sr.list_sessions(user=_user(), db=session)
    assert sid not in {s["id"] for s in active["sessions"]}
    archived = await sr.list_sessions(user=_user(), db=session, archived=True)
    assert sid in {s["id"] for s in archived["sessions"]}

    # owner deletes
    out = await sr.delete_session(sid, user=_user(), db=session)
    assert out["deleted"] and session.get(AgentSession, sid) is None


@pytest.mark.asyncio
async def test_session_with_run_history_must_be_archived_not_deleted(session):
    s = await sr.create_session({"title": "durable"}, user=_user(), db=session)
    session.add(
        AgentSessionRun(
            id="sr_history",
            tenant_id="t1",
            user_id="u1",
            session_id=s["id"],
            run_id="engine-run-history",
            created_at=sr._now(),
        )
    )
    session.commit()

    with pytest.raises(HTTPException) as blocked:
        await sr.delete_session(s["id"], user=_user(), db=session)
    assert (blocked.value.status_code, blocked.value.detail) == (409, "session_has_runs")
    assert session.get(AgentSession, s["id"]) is not None
    assert session.get(AgentSessionRun, "sr_history") is not None

    archived = await sr.archive_session(s["id"], {"archived": True}, user=_user(), db=session)
    assert archived["archived"] is True
